"""Weight-compiled frozen physics layers (Floors 5 & 6) and embedding passport injection."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from simulator.constants import (
    CALC_OUT_START_DIM,
    KERBIN_CONSTANTS,
    PART_PASSPORT_END_DIM,
    PART_PASSPORT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_START_DIM,
    STAGE_SUM_END_DIM,
    STAGE_SUM_START_DIM,
    SYMMETRY_TOKENS,
)
from simulator.parts import (
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    get_part_passport_vector,
)

STAGE_BOUNDARY_TOKENS: tuple[str, ...] = (
    "<s>",
    "</s>",
    "<mission>",
    "</mission>",
    "<rocket>",
    "</rocket>",
    "<flight_plan>",
    "</flight_plan>",
    "[STAGE_SEP]",
    "[DRAFT_1]",
    "[DRAFT_2]",
    "[DRAFT_3]",
)


def inject_part_passports(
    embed_weight: nn.Parameter,
    tokenizer: Tokenizer | None = None,
) -> torch.utils.hooks.RemovableHandle:
    """Write normalized 7-slot part/payload passports into dims 752..758 and lock 752..767 grads.

    Non-part tokens are zeroed across 752..767 so they do not pollute stage accumulation.
    A backward hook zeros gradients on `[:, 752:768]` even under tied `lm_head` weights.
    """
    with torch.no_grad():
        embed_weight[:, PASSPORT_START_DIM:PASSPORT_END_DIM].zero_()
        if tokenizer is not None:
            for token_name in (*KSP_PARTS_CATALOG.keys(), *PAYLOAD_CATALOG.keys()):
                tid = tokenizer.token_to_id(token_name)
                if tid is not None and tid < embed_weight.shape[0]:
                    vec = get_part_passport_vector(token_name)
                    embed_weight[tid, PART_PASSPORT_START_DIM:PART_PASSPORT_END_DIM] = torch.tensor(
                        vec,
                        dtype=embed_weight.dtype,
                        device=embed_weight.device,
                    )

    def _zero_passport_grad(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out[:, PASSPORT_START_DIM:PASSPORT_END_DIM] = 0.0
        return out

    return embed_weight.register_hook(_zero_passport_grad)


class FrozenStageAccumulatorLayer(nn.Module):
    """Floor 5: Frozen causal stage accumulator over passport dims 752..758 -> 759..764.

    For every position `t`, attends causally to all part tokens within the current stage
    (after the previous boundary token), handles `SYM_X*` multipliers applied to the
    preceding part, and writes `[stage_m_wet/10, stage_m_dry/10, stage_thrust_asl/1000,
    stage_thrust_vac/1000, stage_isp_vac/400, stage_cost/10000]` into dims `759..764`.
    """

    def __init__(self, vocab_size: int, tokenizer: Tokenizer | None = None) -> None:
        super().__init__()
        boundary_mask = torch.zeros(vocab_size, dtype=torch.bool)
        sym_extra = torch.zeros(vocab_size, dtype=torch.float32)
        part_mask = torch.zeros(vocab_size, dtype=torch.bool)

        if tokenizer is not None:
            for tok in STAGE_BOUNDARY_TOKENS:
                tid = tokenizer.token_to_id(tok)
                if tid is not None and tid < vocab_size:
                    boundary_mask[tid] = True
            for tok, mult in SYMMETRY_TOKENS.items():
                tid = tokenizer.token_to_id(tok)
                if tid is not None and tid < vocab_size:
                    sym_extra[tid] = float(mult - 1)
            for tok in (*KSP_PARTS_CATALOG.keys(), *PAYLOAD_CATALOG.keys()):
                tid = tokenizer.token_to_id(tok)
                if tid is not None and tid < vocab_size:
                    part_mask[tid] = True

        self.register_buffer("stage_boundary_mask", boundary_mask)
        self.register_buffer("sym_extra_mult", sym_extra)
        self.register_buffer("is_part_mask", part_mask)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Accumulate current-stage part passports into dims 759..764 without modifying 0..751."""
        batch_size, seq_len, _ = x.shape
        device = x.device

        passports = x[:, :, PART_PASSPORT_START_DIM:PART_PASSPORT_END_DIM].float().detach()

        if input_ids is None:
            # Fallback if input_ids is omitted: infer active part slots directly from non-zero passports.
            is_part = passports.abs().sum(dim=-1) > 1e-8
            seg_id = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
            sym_extra = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=device)
        else:
            boundary = self.stage_boundary_mask[input_ids]
            # Exclusive cumsum so boundary tokens like [STAGE_SEP] still inspect the completed stage,
            # while subsequent tokens start a fresh stage accumulator.
            exclusive_boundary = F.pad(boundary[:, :-1], (1, 0), value=False)
            seg_id = torch.cumsum(exclusive_boundary.to(torch.long), dim=1)
            is_part = self.is_part_mask[input_ids]
            sym_extra = self.sym_extra_mult[input_ids]

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        same_seg = (seg_id.unsqueeze(-1) == seg_id.unsqueeze(-2)) & causal.unsqueeze(0)

        # Resolve SYM_X* tokens to the most recent preceding part in the same stage.
        strict_causal = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=-1
        )
        part_candidates = (
            (seg_id.unsqueeze(-1) == seg_id.unsqueeze(-2))
            & strict_causal.unsqueeze(0)
            & is_part.unsqueeze(1)
        )
        pos_j = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        scored_pos = torch.where(part_candidates, pos_j, -1)
        last_part_idx = scored_pos.argmax(dim=-1)
        has_prev_part = part_candidates.any(dim=-1)

        gathered_passport = torch.gather(
            passports,
            dim=1,
            index=last_part_idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, 7),
        )
        sym_passport = torch.where(
            has_prev_part.unsqueeze(-1),
            gathered_passport * sym_extra.unsqueeze(-1),
            torch.zeros_like(passports),
        )
        eff_passports = passports + sym_passport

        # Thrust-weighted harmonic mean Isp uses normalized mass_flow = thrust_vac_norm / isp_vac_norm.
        # Specific impulse is intensive, so SYM_X* scales thrust/mass_flow without multiplying Isp.
        thrust_vac_norm = eff_passports[..., 3]
        base_isp_vac_norm = torch.where(
            has_prev_part & (sym_extra > 0.0),
            gathered_passport[..., 5],
            passports[..., 5],
        )
        mass_flow_norm = torch.where(
            base_isp_vac_norm > 1e-8,
            thrust_vac_norm / base_isp_vac_norm.clamp(min=1e-8),
            torch.zeros_like(thrust_vac_norm),
        )

        # Values to sum across the stage: [m_wet, m_dry, thrust_asl, thrust_vac, mass_flow, cost]
        accum_inputs = torch.stack(
            [
                eff_passports[..., 0],
                eff_passports[..., 1],
                eff_passports[..., 2],
                thrust_vac_norm,
                mass_flow_norm,
                eff_passports[..., 6],
            ],
            dim=-1,
        )
        sums = torch.bmm(same_seg.to(torch.float32), accum_inputs)

        sum_thrust_vac = sums[..., 3]
        sum_mass_flow = sums[..., 4]
        stage_isp_vac_norm = torch.where(
            sum_mass_flow > 1e-8,
            sum_thrust_vac / sum_mass_flow.clamp(min=1e-8),
            torch.zeros_like(sum_thrust_vac),
        )

        stage_sums = torch.stack(
            [
                sums[..., 0],
                sums[..., 1],
                sums[..., 2],
                sum_thrust_vac,
                stage_isp_vac_norm,
                sums[..., 5],
            ],
            dim=-1,
        ).to(x.dtype)

        return torch.cat(
            [
                x[:, :, :STAGE_SUM_START_DIM],
                stage_sums,
                x[:, :, STAGE_SUM_END_DIM:],
            ],
            dim=-1,
        )


class FrozenPhysicsCalculatorLayer(nn.Module):
    """Floor 6: Frozen FFN physics calculator computing [TWR, dV_vac/1000, G_max] in dims 765..767."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        del input_ids
        sums = x[:, :, STAGE_SUM_START_DIM:STAGE_SUM_END_DIM].float().detach()

        m_wet = sums[..., 0] * 10.0
        m_dry = sums[..., 1] * 10.0
        thrust_asl = sums[..., 2] * 1000.0
        thrust_vac = sums[..., 3] * 1000.0
        isp_vac = sums[..., 4] * 400.0

        g0 = KERBIN_CONSTANTS["G0"]

        twr = torch.where(
            m_wet > 1e-6,
            thrust_asl / (m_wet * g0).clamp(min=1e-6),
            torch.zeros_like(m_wet),
        )
        mass_ratio = torch.where(
            (m_wet > m_dry) & (m_dry > 1e-6),
            m_wet / m_dry.clamp(min=1e-6),
            torch.ones_like(m_wet),
        )
        dv_vac_norm = torch.where(
            (isp_vac > 1e-6) & (mass_ratio > 1.0),
            isp_vac * g0 * torch.log(mass_ratio) / 1000.0,
            torch.zeros_like(m_wet),
        )
        g_max = torch.where(
            (m_dry > 1e-6) & (thrust_vac > 0.0),
            thrust_vac / (m_dry * g0).clamp(min=1e-6),
            torch.zeros_like(m_dry),
        )

        # Keep frozen MLP graph-free and numerically exact via analytical physics registers.
        calc_out = torch.stack([twr, dv_vac_norm, g_max], dim=-1).to(x.dtype)
        return torch.cat([x[:, :, :CALC_OUT_START_DIM], calc_out], dim=-1)
