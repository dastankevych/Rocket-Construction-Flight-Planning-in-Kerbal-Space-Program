"""Standalone Stage 2 Midtrain training script initialized from Stage 1 weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from model.config import RocketModelConfig
from model.physics_layers import inject_part_passports
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer
from simulator.constants import (
    CALC_OUT_START_DIM,
    PART_PASSPORT_END_DIM,
    PART_PASSPORT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_SCALES,
    PASSPORT_START_DIM,
    STAGE_SUM_END_DIM,
    STAGE_SUM_START_DIM,
)
from simulator.parts import (
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    get_part_passport_vector,
    parse_stage_tokens,
)


class MemmapTokenDataset(Dataset[torch.Tensor]):
    """Contiguous fixed-length token sequence dataset backed by a uint16 memmap shard."""

    def __init__(self, bin_path: Path | str, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Token binary shard not found: {self.bin_path}")
        self.seq_len = int(seq_len)
        file_bytes = self.bin_path.stat().st_size
        self.total_tokens = file_bytes // np.dtype(np.uint16).itemsize
        self.num_samples = self.total_tokens // self.seq_len
        if self.num_samples < 1:
            raise ValueError(
                f"Binary file {self.bin_path} has {self.total_tokens} tokens, "
                f"fewer than seq_len={self.seq_len}"
            )
        self._memmap: np.memmap | None = None

    def _get_memmap(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._memmap

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        mm = self._get_memmap()
        start = idx * self.seq_len
        chunk = np.asarray(mm[start : start + self.seq_len], dtype=np.int64)
        return torch.from_numpy(chunk)


def compute_cosine_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def resolve_device(requested: str, local_rank: int) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{local_rank}")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device(f"cuda:{local_rank}")
    return torch.device(requested)


def build_optimizer(
    model: RocketTransformer,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create a fresh AdamW exempting embed_tokens.weight and 1D params from weight decay."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    embed_id = id(model.embed_tokens.weight)
    seen: set[int] = set()

    for param in model.parameters():
        pid = id(param)
        if not param.requires_grad or pid in seen:
            continue
        seen.add(pid)
        if param.ndim >= 2 and pid != embed_id:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)


def load_init_weights_with_passports(
    model: RocketTransformer,
    init_from_path: Path | str,
    tokenizer: Tokenizer,
) -> dict[str, Any]:
    """Load Stage 1 checkpoint weights, re-bind passport hook, and enforce Floors 5-6 freeze."""
    ckpt_path = Path(init_from_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    # Remove initial constructor hook before re-injecting exact passports & binding one hook.
    old_handle = getattr(model, "_passport_hook_handle", None)
    if old_handle is not None:
        old_handle.remove()
    model._passport_hook_handle = inject_part_passports(model.embed_tokens.weight, tokenizer)
    model.configure_trainable_parameters()

    for idx in (model.config.stage_accumulator_layer_idx, model.config.physics_calculator_layer_idx):
        for p in model.layers[idx].parameters():
            if p.requires_grad:
                raise RuntimeError(f"Physics floor layer {idx} must remain frozen (requires_grad=False)")

    return ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def verify_passport_integrity(model: RocketTransformer, tokenizer: Tokenizer) -> None:
    """Assert dims 752..767 in embed_tokens match factory part passports exactly."""
    w = model.embed_tokens.weight.detach().float().cpu()
    part_ids: set[int] = set()
    for tok_name in (*KSP_PARTS_CATALOG.keys(), *PAYLOAD_CATALOG.keys()):
        tid = tokenizer.token_to_id(tok_name)
        if tid is None:
            raise AssertionError(f"Missing catalog token in tokenizer: {tok_name}")
        part_ids.add(tid)
        expected = torch.tensor(get_part_passport_vector(tok_name), dtype=torch.float32)
        actual = w[tid, PART_PASSPORT_START_DIM:PART_PASSPORT_END_DIM]
        if not torch.allclose(actual, expected, atol=1e-6):
            raise AssertionError(f"Passport mismatch for {tok_name}: expected {expected.tolist()}, got {actual.tolist()}")
        if not torch.allclose(w[tid, STAGE_SUM_START_DIM:PASSPORT_END_DIM], torch.zeros(9), atol=1e-6):
            raise AssertionError(f"Non-zero accumulator/calc passport slots for {tok_name}")

    non_part_mask = torch.ones(w.shape[0], dtype=torch.bool)
    for pid in part_ids:
        non_part_mask[pid] = False
    if w[non_part_mask, PASSPORT_START_DIM:PASSPORT_END_DIM].abs().max().item() > 1e-6:
        raise AssertionError("Non-part tokens have non-zero entries in passport dims 752..767")


@torch.no_grad()
def verify_physics_floors(
    model: RocketTransformer,
    tokenizer: Tokenizer,
    device: torch.device,
) -> list[dict[str, float]]:
    """Verify exact Floors 5 & 6 outputs across single-stage, SYM_X4 SRB, and [STAGE_SEP] probes."""
    was_training = model.training
    model.eval()
    calc_id = tokenizer.token_to_id("[CALC]")
    if calc_id is None:
        raise AssertionError("Tokenizer missing [CALC] token")

    probes: list[tuple[str, list[list[str]]]] = [
        (
            "<s> DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC] </s>",
            [["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]],
        ),
        (
            "<s> DECOUPLER + TANK_FLT800 + ENG_SWIVEL + SRB_HAMMER + SYM_X4 + FINS_BASIC + SYM_X4 [CALC] </s>",
            [["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", "SYM_X4", "FINS_BASIC", "SYM_X4"]],
        ),
        (
            (
                "<s> PAYLOAD_1.2T + TANK_FLT400 + ENG_TERRIER [CALC] [STAGE_SEP] "
                "PAYLOAD_3.9T + DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC] </s>"
            ),
            [
                ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"],
                ["PAYLOAD_3.9T", "DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"],
            ],
        ),
    ]

    results: list[dict[str, float]] = []
    for text, stages in probes:
        ids = tokenizer.encode(text).ids
        calc_positions = [i for i, tid in enumerate(ids) if tid == calc_id]
        if len(calc_positions) != len(stages):
            raise AssertionError(f"Expected {len(stages)} [CALC] tokens in probe, got {len(calc_positions)}")
        hidden = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device))["hidden_states"][0]

        for pos, stage_toks in zip(calc_positions, stages, strict=True):
            expected = parse_stage_tokens(stage_toks)
            sums = hidden[pos, STAGE_SUM_START_DIM:STAGE_SUM_END_DIM].float().cpu()
            calc = hidden[pos, CALC_OUT_START_DIM:PASSPORT_END_DIM].float().cpu()

            m_wet = sums[0].item() * PASSPORT_SCALES["m_wet"]
            m_dry = sums[1].item() * PASSPORT_SCALES["m_dry"]
            isp_vac = sums[4].item() * PASSPORT_SCALES["isp_vac"]
            cost = sums[5].item() * PASSPORT_SCALES["cost"]
            twr = calc[0].item() * PASSPORT_SCALES["twr"]
            dv = calc[1].item() * PASSPORT_SCALES["dv_vac"]
            g_max = calc[2].item() * PASSPORT_SCALES["g_max"]

            if (
                abs(m_wet - expected.m_wet) > 1e-3
                or abs(m_dry - expected.m_dry) > 1e-3
                or abs(isp_vac - expected.isp_vac) > 0.1
                or abs(cost - expected.cost) > 1.0
                or abs(twr - expected.twr_asl) > 1e-2
                or abs(dv - expected.dv_vac) > 1.0
                or abs(g_max - expected.g_max) > 1e-2
            ):
                raise AssertionError(
                    f"Floors 5-6 probe mismatch on {stage_toks}: "
                    f"expected (twr={expected.twr_asl:.3f}, dv={expected.dv_vac:.2f}, isp={expected.isp_vac:.1f}) "
                    f"got (twr={twr:.3f}, dv={dv:.2f}, isp={isp_vac:.1f})"
                )
            results.append({"twr_asl": twr, "dv_vac": dv, "g_max": g_max, "isp_vac": isp_vac})

    if was_training:
        model.train()
    return results


@torch.no_grad()
def evaluate_validation_loss(
    model: torch.nn.Module,
    val_loader: DataLoader[torch.Tensor],
    device: torch.device,
    autocast_ctx: Any,
    max_batches: int = 20,
    is_distributed: bool = False,
) -> float:
    """Compute average cross-entropy loss on a validation shard."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    batches = 0
    for batch in val_loader:
        input_ids = batch.to(device, non_blocking=True)
        with autocast_ctx():
            out = model(input_ids=input_ids, labels=input_ids)
            total_loss += float(out["loss"].item())
        batches += 1
        if batches >= max_batches:
            break
    if was_training:
        model.train()

    if batches == 0:
        return float("nan")
    avg_loss = total_loss / batches
    if is_distributed:
        tensor = torch.tensor([total_loss, float(batches)], device=device, dtype=torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        avg_loss = float(tensor[0].item() / max(1.0, tensor[1].item()))
    return avg_loss


def save_checkpoint(
    checkpoint_dir: Path,
    model: RocketTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float | None,
    replay_val_loss: float | None,
    model_config: RocketModelConfig,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "val_loss": val_loss,
        "replay_val_loss": replay_val_loss,
        "model_config": model_config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    step_path = checkpoint_dir / f"step_{step:06d}.pt"
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(payload, step_path)
    torch.save(payload, latest_path)
    return step_path


def save_weights_only(
    checkpoint_dir: Path,
    model: RocketTransformer,
    step: int,
    val_loss: float | None,
    replay_val_loss: float | None,
    model_config: RocketModelConfig,
    filename: str = "stage2_model.pt",
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_path = checkpoint_dir / filename
    torch.save(
        {
            "step": step,
            "val_loss": val_loss,
            "replay_val_loss": replay_val_loss,
            "model_config": model_config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        weights_path,
    )
    return weights_path


def run_midtrain(
    config_path: Path | str,
    init_from_override: Path | str | None = None,
    max_steps_override: int | None = None,
    target_epochs_override: float | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    seq_len_override: int | None = None,
    lr_override: float | None = None,
    min_lr_override: float | None = None,
    eval_interval_override: int | None = None,
    save_interval_override: int | None = None,
    checkpoint_dir_override: Path | None = None,
    device_override: str = "auto",
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run standalone Stage 2 Midtrain loop initialized from Stage 1 checkpoint."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg["output"]
    train_cfg = cfg["training"]
    replay_cfg = cfg.get("replay", {})
    dataset_dir = Path(out_cfg["dataset_dir"])
    train_bin = dataset_dir / out_cfg.get("train_bin_file", "midtrain_train.bin")
    val_bin = dataset_dir / out_cfg.get("val_bin_file", "midtrain_val.bin")
    replay_val_bin = Path(replay_cfg["val_bin_path"]) if replay_cfg.get("val_bin_path") else None
    tok_path = Path(out_cfg["tokenizer_path"])
    init_from = Path(init_from_override or train_cfg["init_from"])

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        rank = 0

    is_main = rank == 0
    device = resolve_device(device_override, local_rank)

    seed = int(cfg["dataset"].get("seed", 1337)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    seq_len = seq_len_override or (128 if smoke_test else int(train_cfg["seq_len"]))
    micro_batch_size = batch_size_override or (2 if smoke_test else int(train_cfg["micro_batch_size"]))
    grad_accum_steps = grad_accum_override or (1 if smoke_test else int(train_cfg["grad_accum_steps"]))
    checkpoint_dir = checkpoint_dir_override or Path(train_cfg["checkpoint_dir"])

    learning_rate = float(lr_override if lr_override is not None else train_cfg["learning_rate"])
    min_lr = float(min_lr_override if min_lr_override is not None else train_cfg["min_lr"])
    weight_decay = float(train_cfg["weight_decay"])

    tokenizer = load_tokenizer(tok_path)
    ckpt_peek = torch.load(init_from, map_location="cpu", weights_only=False)
    if isinstance(ckpt_peek, dict) and "model_config" in ckpt_peek:
        model_cfg = RocketModelConfig.from_dict(ckpt_peek["model_config"])
        model_cfg.max_seq_len = max(model_cfg.max_seq_len, seq_len)
    else:
        model_cfg = RocketModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            max_seq_len=max(2048, seq_len),
        )
    del ckpt_peek

    raw_model = RocketTransformer(model_cfg, tokenizer=tokenizer)
    load_init_weights_with_passports(raw_model, init_from, tokenizer)
    verify_passport_integrity(raw_model, tokenizer)
    raw_model = raw_model.to(device)
    verify_physics_floors(raw_model, tokenizer, device)
    param_stats = raw_model.count_parameters()

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
        if is_distributed
        else raw_model
    )

    train_ds = MemmapTokenDataset(train_bin, seq_len=seq_len)
    val_ds = MemmapTokenDataset(val_bin, seq_len=seq_len)
    replay_val_ds = (
        MemmapTokenDataset(replay_val_bin, seq_len=seq_len)
        if replay_val_bin is not None and replay_val_bin.is_file()
        else None
    )

    tokens_per_step = seq_len * micro_batch_size * grad_accum_steps * max(1, world_size)
    if max_steps_override is not None:
        max_steps = int(max_steps_override)
    elif smoke_test:
        max_steps = 3
    elif target_epochs_override is not None:
        max_steps = max(20, round((train_ds.total_tokens * float(target_epochs_override)) / tokens_per_step))
    else:
        max_steps = int(train_cfg["max_steps"])

    eval_interval = eval_interval_override or (
        max_steps if smoke_test else int(train_cfg.get("eval_interval", max(20, max_steps // 10)))
    )
    save_interval = save_interval_override or (
        max_steps if smoke_test else int(train_cfg.get("save_interval", max(50, max_steps // 4)))
    )
    warmup_steps = min(int(train_cfg.get("warmup_steps", 100)), max_steps)

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if is_distributed
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=micro_batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    replay_val_loader = (
        DataLoader(
            replay_val_ds,
            batch_size=micro_batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=(device.type == "cuda"),
        )
        if replay_val_ds is not None
        else None
    )

    optimizer = build_optimizer(raw_model, learning_rate=learning_rate, weight_decay=weight_decay)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_fp16 = device.type == "cuda" and not use_bf16
    precision_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def _autocast_ctx() -> Any:
        if device.type == "cuda":
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    if is_main:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = checkpoint_dir / "metrics.jsonl"
        print(
            f"[Stage 2 Midtrain] init_from={init_from} device={device} precision={precision_label} "
            f"world_size={world_size} params_total={param_stats['total']:,} "
            f"trainable={param_stats['trainable']:,} frozen={param_stats['frozen']:,} "
            f"train_tokens={train_ds.total_tokens:,} max_steps={max_steps} tok_per_step={tokens_per_step:,}"
        )
    else:
        metrics_path = None

    model.train()
    epoch = 0
    train_iter = iter(train_loader)
    last_train_loss = float("nan")
    last_val_loss: float | None = None
    last_replay_val_loss: float | None = None
    t_start = time.monotonic()

    for step in range(1, max_steps + 1):
        lr = compute_cosine_lr(step - 1, warmup_steps, max_steps, learning_rate, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                batch = next(train_iter)

            input_ids = batch.to(device, non_blocking=True)
            sync_ctx = (
                model.no_sync()
                if (is_distributed and micro_step < grad_accum_steps - 1)
                else nullcontext()
            )
            with sync_ctx:
                with _autocast_ctx():
                    out = model(input_ids=input_ids, labels=input_ids)
                    loss = out["loss"] / float(grad_accum_steps)
                accum_loss += float(loss.item())
                if use_fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

        if use_fp16:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()

        last_train_loss = accum_loss

        val_loss_step: float | None = None
        replay_loss_step: float | None = None
        if step % eval_interval == 0 or step == max_steps:
            val_loss_step = evaluate_validation_loss(
                model=model,
                val_loader=val_loader,
                device=device,
                autocast_ctx=_autocast_ctx,
                max_batches=20,
                is_distributed=is_distributed,
            )
            last_val_loss = val_loss_step
            if replay_val_loader is not None:
                replay_loss_step = evaluate_validation_loss(
                    model=model,
                    val_loader=replay_val_loader,
                    device=device,
                    autocast_ctx=_autocast_ctx,
                    max_batches=20,
                    is_distributed=is_distributed,
                )
                last_replay_val_loss = replay_loss_step

        if is_main and (step == 1 or step % 10 == 0 or val_loss_step is not None):
            elapsed = round(time.monotonic() - t_start, 2)
            record = {
                "step": step,
                "lr": round(lr, 8),
                "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss_step, 5) if val_loss_step is not None else None,
                "replay_val_loss": round(replay_loss_step, 5) if replay_loss_step is not None else None,
                "elapsed_s": elapsed,
            }
            if metrics_path is not None:
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
            msg = f"step {step:05d}/{max_steps} | lr={lr:.2e} | train_loss={last_train_loss:.4f}"
            if val_loss_step is not None:
                msg += f" | val_loss={val_loss_step:.4f}"
            if replay_loss_step is not None:
                msg += f" | replay_val_loss={replay_loss_step:.4f}"
            msg += f" | elapsed={elapsed:.1f}s"
            print(msg)

        if is_main and (step % save_interval == 0 or step == max_steps):
            ckpt_path = save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model=raw_model,
                optimizer=optimizer,
                step=step,
                val_loss=last_val_loss,
                replay_val_loss=last_replay_val_loss,
                model_config=model_cfg,
            )
            print(f"Saved checkpoint: {ckpt_path}")

    if is_main:
        verify_passport_integrity(raw_model, tokenizer)
        verify_physics_floors(raw_model, tokenizer, device)
        weights_path = save_weights_only(
            checkpoint_dir=checkpoint_dir,
            model=raw_model,
            step=max_steps,
            val_loss=last_val_loss,
            replay_val_loss=last_replay_val_loss,
            model_config=model_cfg,
        )
        print(f"Verified passports & Floors 5-6; saved weights-only model: {weights_path}")

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()

    return {
        "steps": max_steps,
        "device": str(device),
        "precision": precision_label,
        "world_size": world_size,
        "params": param_stats,
        "train_tokens": train_ds.total_tokens,
        "val_tokens": val_ds.total_tokens,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "final_replay_val_loss": last_replay_val_loss,
        "checkpoint_dir": str(checkpoint_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Midtrain RocketTransformer.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage2_midtrain.yaml"),
        help="Path to stage2_midtrain.yaml",
    )
    parser.add_argument("--init-from", type=Path, default=None, help="Override Stage 1 checkpoint path.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps.")
    parser.add_argument("--target-epochs", type=float, default=None, help="Compute max steps from train token epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro_batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length.")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=None, help="Override minimum learning rate.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override eval interval.")
    parser.add_argument("--save-interval", type=int, default=None, help="Override save interval.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Override checkpoint directory.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, mps, or cpu.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3-step sanity check (seq_len=128, batch=2).")
    args = parser.parse_args()

    summary = run_midtrain(
        config_path=args.config,
        init_from_override=args.init_from,
        max_steps_override=args.max_steps,
        target_epochs_override=args.target_epochs,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum_steps,
        seq_len_override=args.seq_len,
        lr_override=args.lr,
        min_lr_override=args.min_lr,
        eval_interval_override=args.eval_interval,
        save_interval_override=args.save_interval,
        checkpoint_dir_override=args.checkpoint_dir,
        device_override=args.device,
        smoke_test=args.smoke_test,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
