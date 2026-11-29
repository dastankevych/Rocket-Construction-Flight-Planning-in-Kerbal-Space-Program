"""Stage 1 Pretrain training script supporting single/multi-GPU DDP (torchrun), MPS, and CPU."""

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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from model.config import RocketModelConfig
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer


class MemmapTokenDataset(Dataset[torch.Tensor]):
    """Contiguous fixed-length token sequence dataset backed by a uint16 memmap binary file."""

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
    """Create AdamW over trainable parameters only (excluding frozen Floors 5 & 6).

    Exempts `embed_tokens.weight` (shared with `lm_head.weight`) from weight decay so
    decoupled AdamW decay never shrinks the frozen passport columns (dims 752..767).
    """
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


@torch.no_grad()
def evaluate_validation_loss(
    model: torch.nn.Module,
    val_loader: DataLoader[torch.Tensor],
    device: torch.device,
    autocast_ctx: Any,
    max_batches: int = 20,
    is_distributed: bool = False,
) -> float:
    """Compute average cross-entropy loss on validation shard."""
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
    model_config: RocketModelConfig,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "val_loss": val_loss,
        "model_config": model_config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    step_path = checkpoint_dir / f"step_{step:06d}.pt"
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(payload, step_path)
    torch.save(payload, latest_path)
    return step_path


def run_pretrain(
    config_path: Path | str,
    max_steps_override: int | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    seq_len_override: int | None = None,
    eval_interval_override: int | None = None,
    save_interval_override: int | None = None,
    checkpoint_dir_override: Path | None = None,
    device_override: str = "auto",
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 Pretrain loop with optional DDP, mixed precision, and checkpointing."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg["output"]
    train_cfg = cfg["training"]
    dataset_dir = Path(out_cfg["dataset_dir"])
    train_bin = dataset_dir / out_cfg.get("train_bin_file", "pretrain_train.bin")
    val_bin = dataset_dir / out_cfg.get("val_bin_file", "pretrain_val.bin")
    tok_path = Path(out_cfg["tokenizer_path"])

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

    seed = int(cfg["dataset"].get("seed", 42)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    seq_len = seq_len_override or (128 if smoke_test else int(train_cfg["seq_len"]))
    micro_batch_size = batch_size_override or (2 if smoke_test else int(train_cfg["micro_batch_size"]))
    grad_accum_steps = grad_accum_override or (1 if smoke_test else int(train_cfg["grad_accum_steps"]))
    max_steps = max_steps_override or (3 if smoke_test else int(train_cfg["max_steps"]))
    eval_interval = eval_interval_override or (max_steps if smoke_test else int(train_cfg["eval_interval"]))
    save_interval = save_interval_override or (max_steps if smoke_test else int(train_cfg["save_interval"]))
    checkpoint_dir = checkpoint_dir_override or Path(train_cfg["checkpoint_dir"])

    learning_rate = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_lr"])
    weight_decay = float(train_cfg["weight_decay"])
    warmup_steps = min(int(train_cfg["warmup_steps"]), max_steps)

    tokenizer = load_tokenizer(tok_path)
    model_cfg = RocketModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        max_seq_len=max(2048, seq_len),
    )
    raw_model = RocketTransformer(model_cfg, tokenizer=tokenizer).to(device)
    param_stats = raw_model.count_parameters()

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
        if is_distributed
        else raw_model
    )

    train_ds = MemmapTokenDataset(train_bin, seq_len=seq_len)
    val_ds = MemmapTokenDataset(val_bin, seq_len=seq_len)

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
            f"[Stage 1 Pretrain] device={device} precision={precision_label} world_size={world_size} "
            f"params_total={param_stats['total']:,} trainable={param_stats['trainable']:,} "
            f"frozen={param_stats['frozen']:,} train_tokens={train_ds.total_tokens:,}"
        )
    else:
        metrics_path = None

    model.train()
    epoch = 0
    train_iter = iter(train_loader)
    last_train_loss = float("nan")
    last_val_loss: float | None = None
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

        if is_main and (step == 1 or step % 10 == 0 or val_loss_step is not None):
            elapsed = round(time.monotonic() - t_start, 2)
            record = {
                "step": step,
                "lr": round(lr, 8),
                "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss_step, 5) if val_loss_step is not None else None,
                "elapsed_s": elapsed,
            }
            if metrics_path is not None:
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
            print(
                f"step {step:05d}/{max_steps} | lr={lr:.2e} | "
                f"train_loss={last_train_loss:.4f}"
                + (f" | val_loss={val_loss_step:.4f}" if val_loss_step is not None else "")
                + f" | elapsed={elapsed:.1f}s"
            )

        if is_main and (step % save_interval == 0 or step == max_steps):
            ckpt_path = save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model=raw_model,
                optimizer=optimizer,
                step=step,
                val_loss=last_val_loss,
                model_config=model_cfg,
            )
            print(f"Saved checkpoint: {ckpt_path}")

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()

    return {
        "steps": max_steps,
        "device": str(device),
        "world_size": world_size,
        "params": param_stats,
        "train_tokens": train_ds.total_tokens,
        "val_tokens": val_ds.total_tokens,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "checkpoint_dir": str(checkpoint_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Pretrain RocketTransformer.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1_pretrain.yaml"),
        help="Path to stage1_pretrain.yaml",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro_batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Override eval interval.")
    parser.add_argument("--save-interval", type=int, default=None, help="Override save interval.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Override checkpoint output directory.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device: auto, cuda, mps, or cpu.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run quick 3-step sanity check (seq_len=128, batch=2, grad_accum=1).",
    )
    args = parser.parse_args()

    summary = run_pretrain(
        config_path=args.config,
        max_steps_override=args.max_steps,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum_steps,
        seq_len_override=args.seq_len,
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
