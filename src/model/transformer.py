"""12-layer hybrid Llama-style Transformer (~77-100M) with frozen physics Floors 5 & 6."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from model.config import RocketModelConfig
from model.physics_layers import (
    FrozenPhysicsCalculatorLayer,
    FrozenStageAccumulatorLayer,
    inject_part_passports,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm + self.eps)
        return out.to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) cos/sin cache."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:seq_len].to(dtype),
            self.sin_cached[:seq_len].to(dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos_b) + (_rotate_half(q) * sin_b), (k * cos_b) + (_rotate_half(k) * sin_b)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and PyTorch SDPA."""

    def __init__(self, config: RocketModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.d_head = config.d_head
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rotary = RotaryEmbedding(config.d_head, config.max_seq_len, theta=config.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)

        cos, sin = self.rotary(seq_len, q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(attn_out)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, config: RocketModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MaskedTransformerBlock(nn.Module):
    """Trainable decoder layer whose residual writes are masked to zero on dims 752..767."""

    def __init__(self, config: RocketModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLUFFN(config)

        mask = torch.ones(config.d_model, dtype=torch.float32)
        mask[config.passport_start_dim : config.passport_end_dim] = 0.0
        self.register_buffer("residual_write_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        del input_ids
        mask = self.residual_write_mask.to(x.dtype)
        x = x + mask * self.attn(self.norm1(x))
        x = x + mask * self.mlp(self.norm2(x))
        return x


class RocketTransformer(nn.Module):
    """Hybrid 12-layer Transformer with locked passport corridor (752..767) and Floors 5-6."""

    def __init__(
        self,
        config: RocketModelConfig,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        layers: list[nn.Module] = []
        for idx in range(config.num_layers):
            if idx == config.stage_accumulator_layer_idx:
                layers.append(FrozenStageAccumulatorLayer(config.vocab_size, tokenizer=tokenizer))
            elif idx == config.physics_calculator_layer_idx:
                layers.append(FrozenPhysicsCalculatorLayer())
            else:
                layers.append(MaskedTransformerBlock(config))
        self.layers = nn.ModuleList(layers)

        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._passport_hook_handle = inject_part_passports(self.embed_tokens.weight, tokenizer)
        self.configure_trainable_parameters()

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.02
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def configure_trainable_parameters(self) -> None:
        """Freeze physics Floors 5 & 6 while keeping trainable blocks & non-passport embeddings active."""
        for idx, layer in enumerate(self.layers):
            trainable = idx not in (
                self.config.stage_accumulator_layer_idx,
                self.config.physics_calculator_layer_idx,
            )
            for param in layer.parameters():
                param.requires_grad = trainable

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, input_ids=input_ids)

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        out: dict[str, torch.Tensor] = {"logits": logits, "hidden_states": x}
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            out["loss"] = loss
        return out

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts."""
        seen: set[int] = set()
        total = 0
        trainable = 0
        for p in self.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    @staticmethod
    def estimate_scale_factor(num_layers: int) -> float:
        return 1.0 / math.sqrt(2.0 * num_layers)
