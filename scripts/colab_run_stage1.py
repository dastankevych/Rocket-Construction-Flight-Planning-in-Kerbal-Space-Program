"""Automate Stage 1 Pretrain execution on Google Colab GPU via the local `colab` CLI."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "stage1_pretrain_colab.ipynb"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "checkpoints" / "stage1_pretrain"
GPU_PRIORITY_ORDER: tuple[str, ...] = ("H100", "A100", "L4", "T4")


def build_stage1_bundle(bundle_path: Path, rebuild_full: bool = False) -> Path:
    """Package repo code, config, notebook, tokenizer, and pretrain shards into a tarball."""
    required_paths: list[Path] = [
        REPO_ROOT / "src",
        REPO_ROOT / "configs",
        REPO_ROOT / "pyproject.toml",
        DEFAULT_NOTEBOOK_PATH,
    ]
    if not rebuild_full:
        required_paths.extend(
            [
                REPO_ROOT / "artifacts" / "tokenizers" / "ksp_tokenizer_8k.json",
                REPO_ROOT / "artifacts" / "datasets" / "pretrain" / "pretrain_train.bin",
                REPO_ROOT / "artifacts" / "datasets" / "pretrain" / "pretrain_val.bin",
            ]
        )

    optional_paths: list[Path] = [
        REPO_ROOT / "artifacts" / "datasets" / "pretrain" / "dataset_stats.json",
    ]
    if rebuild_full:
        tok = REPO_ROOT / "artifacts" / "tokenizers" / "ksp_tokenizer_8k.json"
        if tok.is_file():
            optional_paths.append(tok)

    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing required path for Colab bundle: {p}")

    def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
            return None
        return info

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for p in required_paths:
            tar.add(p, arcname=str(p.relative_to(REPO_ROOT)), filter=_tar_filter)
        for p in optional_paths:
            if p.exists():
                tar.add(p, arcname=str(p.relative_to(REPO_ROOT)), filter=_tar_filter)

    return bundle_path


def _run_cmd(cmd: list[str], stream: bool = False) -> str:
    """Run a subprocess command, optionally streaming stdout/stderr live while capturing output."""
    if not stream:
        subprocess.run(cmd, check=True, text=True)
        return ""

    captured: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        captured.append(line)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd, output="".join(captured))
    return "".join(captured)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _allocate_colab_gpu(session: str, requested_gpu: str) -> str:
    """Allocate a Colab session, probing H100 -> A100 -> L4 -> T4 when requested_gpu == 'auto'."""
    tiers = GPU_PRIORITY_ORDER if requested_gpu == "auto" else (requested_gpu,)
    errors: list[str] = []
    for tier in tiers:
        print(f"[colab_run_stage1] Requesting Colab session={session!r} with gpu={tier}...")
        proc = subprocess.run(
            ["colab", "new", "-s", session, "--gpu", tier],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            if proc.stdout.strip():
                print(proc.stdout.strip())
            print(f"[colab_run_stage1] Allocated GPU tier: {tier}")
            return tier

        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        first_line = detail.splitlines()[-1] if detail else f"exit code {proc.returncode}"
        print(f"[colab_run_stage1] GPU tier {tier} unavailable ({first_line}); trying next...")
        errors.append(f"{tier}: {detail}")

    raise RuntimeError(
        "Failed to allocate Colab GPU session across tiers "
        f"{tiers}:\n" + "\n".join(errors)
    )


def _download_with_verify(
    session: str,
    remote_path: str,
    local_path: Path,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    retries: int = 3,
) -> Path:
    """Download a file from Colab with retry and SHA-256 / size verification."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        if local_path.exists():
            local_path.unlink()
        try:
            print(
                f"[colab_run_stage1] Downloading ({attempt}/{retries}) "
                f"{remote_path} -> {local_path}..."
            )
            subprocess.run(
                ["colab", "download", "-s", session, remote_path, str(local_path)],
                check=True,
                text=True,
            )
            if not local_path.is_file() or local_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded file is missing or empty: {local_path}")

            actual_size = local_path.stat().st_size
            if expected_size is not None and actual_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {local_path.name}: expected {expected_size}, got {actual_size}"
                )

            if expected_sha256 is not None:
                actual_sha = _sha256_file(local_path)
                if actual_sha != expected_sha256:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {local_path.name}: "
                        f"expected {expected_sha256}, got {actual_sha}"
                    )

            print(
                f"[colab_run_stage1] Verified {local_path.name}: "
                f"{actual_size / (1024**2):.2f} MiB"
                + (f" (sha256={expected_sha256[:12]}...)" if expected_sha256 else "")
            )
            return local_path
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            last_err = exc
            print(f"[colab_run_stage1] Download attempt {attempt}/{retries} failed: {exc}")

    raise RuntimeError(f"Failed to download {remote_path} after {retries} attempts: {last_err}")


def _verify_local_checkpoints(output_dir: Path) -> None:
    """Verify downloaded model checkpoints exist, are non-empty, and load cleanly in PyTorch."""
    import torch

    for name in ("stage1_model.pt", "latest.pt"):
        ckpt_path = output_dir / name
        if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected local checkpoint missing or empty: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" not in payload or "model_config" not in payload:
            raise ValueError(f"Checkpoint {ckpt_path} is missing model_state_dict/model_config")
        n_tensors = len(payload["model_state_dict"])
        step = payload.get("step")
        val_loss = payload.get("val_loss")
        print(
            f"[colab_run_stage1] Verified local checkpoint {name}: "
            f"step={step}, val_loss={val_loss}, tensors={n_tensors}, "
            f"size={ckpt_path.stat().st_size / (1024**2):.2f} MiB"
        )


def _cell_source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _make_stream_output(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    return [
        {
            "name": "stdout",
            "output_type": "stream",
            "text": text.splitlines(keepends=True),
        }
    ]


def _make_image_output(img_path: Path) -> dict[str, Any]:
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return {
        "data": {"image/png": encoded, "text/plain": ["<Figure>"]},
        "metadata": {},
        "output_type": "display_data",
    }


def run_stage1_on_colab(
    gpu: str = "auto",
    session: str = "rocket-stage1",
    target_epochs: float = 4.0,
    max_steps: int | None = None,
    batch_size: int = 16,
    grad_accum: int = 8,
    seq_len: int = 1024,
    rebuild_full: bool = False,
    keep_session: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    notebook_path: Path = DEFAULT_NOTEBOOK_PATH,
    dry_run: bool = False,
) -> Path:
    """Provision a Colab GPU VM, upload bundle, run notebook cells, download outputs, and stop VM."""
    if shutil.which("colab") is None:
        raise RuntimeError("`colab` CLI not found on PATH.")
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    executed_nb = copy.deepcopy(nb)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env_vars = [
        f"REBUILD_FULL_DATASET={'1' if rebuild_full else '0'}",
        f"SEQ_LEN={seq_len}",
        f"MICRO_BATCH_SIZE={batch_size}",
        f"GRAD_ACCUM_STEPS={grad_accum}",
        f"TARGET_EPOCHS={target_epochs}",
        f"MAX_STEPS_OVERRIDE={'' if max_steps is None else max_steps}",
    ]

    with tempfile.TemporaryDirectory(prefix="rocket_colab_stage1_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        bundle_path = build_stage1_bundle(
            tmp_dir / "rocket_stage1_bundle.tar.gz", rebuild_full=rebuild_full
        )
        bundle_mb = bundle_path.stat().st_size / (1024**2)
        print(f"[colab_run_stage1] Built bundle: {bundle_path} ({bundle_mb:.2f} MiB)")

        if dry_run:
            print("[colab_run_stage1] Dry run enabled — skipping Colab VM allocation.")
            tiers = list(GPU_PRIORITY_ORDER) if gpu == "auto" else [gpu]
            print(f"  1. colab new -s {session} --gpu <{' -> '.join(tiers)}>")
            print(
                f"  2. colab upload -s {session} {bundle_path} /content/rocket_stage1_bundle.tar.gz"
            )
            print(
                f"  3. Execute {sum(1 for c in nb['cells'] if c['cell_type'] == 'code')} cells "
                f"with env={env_vars}"
            )
            print(
                f"  4. Download & verify checksums, stage1_small_outputs.tar.gz, "
                f"stage1_model.pt, latest.pt -> {output_dir}"
            )
            if not keep_session:
                print(f"  5. colab stop -s {session}")
            return output_dir

        session_allocated = False
        try:
            allocated_gpu = _allocate_colab_gpu(session=session, requested_gpu=gpu)
            session_allocated = True

            print("[colab_run_stage1] Uploading bundle to /content/rocket_stage1_bundle.tar.gz...")
            _run_cmd(
                [
                    "colab",
                    "upload",
                    "-s",
                    session,
                    str(bundle_path),
                    "/content/rocket_stage1_bundle.tar.gz",
                ]
            )

            exec_counter = 0
            for idx, cell in enumerate(executed_nb["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                exec_counter += 1
                code_src = _cell_source_text(cell)
                sentinel = "__COLAB_CELL_OK__"
                cell_file = tmp_dir / f"cell_{idx:02d}.py"
                cell_file.write_text(f"{code_src}\nprint({sentinel!r})\n", encoding="utf-8")

                cmd = ["colab", "exec", "-s", session, "--timeout", "0", "-f", str(cell_file)]
                if exec_counter == 1:
                    for kv in env_vars:
                        cmd.extend(["--env", kv])

                plot_capture_path = tmp_dir / f"cell_{idx:02d}_plot.png"
                if cell.get("id") == "cell-5-plot-loss":
                    cmd.extend(["--output-image", str(plot_capture_path)])

                print(
                    f"\n[colab_run_stage1] === Executing cell {exec_counter} "
                    f"({cell.get('id', idx)}) on {allocated_gpu} ==="
                )
                out_text = _run_cmd(cmd, stream=True)
                if sentinel not in out_text:
                    raise RuntimeError(
                        f"Colab cell {exec_counter} ({cell.get('id', idx)}) failed "
                        "(missing completion sentinel)"
                    )

                cleaned_lines = [
                    line for line in out_text.splitlines(keepends=True) if sentinel not in line
                ]
                cell["execution_count"] = exec_counter
                cell_outputs = _make_stream_output("".join(cleaned_lines))
                if plot_capture_path.is_file():
                    cell_outputs.append(_make_image_output(plot_capture_path))
                cell["outputs"] = cell_outputs

            checksums_path = _download_with_verify(
                session=session,
                remote_path="/content/stage1_checksums.json",
                local_path=output_dir / "stage1_checksums.json",
            )
            checksums_payload = json.loads(checksums_path.read_text(encoding="utf-8"))
            files_meta = checksums_payload["files"]

            small_meta = files_meta["stage1_small_outputs.tar.gz"]
            small_archive = _download_with_verify(
                session=session,
                remote_path=small_meta["remote_path"],
                local_path=output_dir / "stage1_small_outputs.tar.gz",
                expected_sha256=small_meta["sha256"],
                expected_size=int(small_meta["size_bytes"]),
            )
            with tarfile.open(small_archive, "r:gz") as tar:
                tar.extractall(output_dir)

            for ckpt_key in ("stage1_model.pt", "latest.pt"):
                meta = files_meta[ckpt_key]
                _download_with_verify(
                    session=session,
                    remote_path=meta["remote_path"],
                    local_path=output_dir / ckpt_key,
                    expected_sha256=meta["sha256"],
                    expected_size=int(meta["size_bytes"]),
                )

            executed_nb_path = output_dir / "stage1_pretrain_colab_executed.ipynb"
            executed_nb_path.write_text(
                json.dumps(executed_nb, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"[colab_run_stage1] Saved executed notebook: {executed_nb_path}")
        finally:
            if session_allocated and not keep_session:
                print(f"[colab_run_stage1] Stopping Colab session={session!r}...")
                subprocess.run(["colab", "stop", "-s", session], check=False)

    _verify_local_checkpoints(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run notebooks/stage1_pretrain_colab.ipynb on Google Colab GPU via `colab` CLI."
    )
    parser.add_argument(
        "--gpu",
        choices=("auto", "H100", "A100", "L4", "T4"),
        default="auto",
        help="Colab GPU accelerator; 'auto' probes H100 -> A100 -> L4 -> T4 (default: auto).",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="rocket-stage1",
        help="Colab session name (default: rocket-stage1).",
    )
    parser.add_argument(
        "--target-epochs",
        type=float,
        default=4.0,
        help="Target passes over train_tokens when --max-steps is unset (default: 4).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Explicit max optimizer steps override (default: auto from --target-epochs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Micro batch size (default: 16).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps (default: 8).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="Sequence length (default: 1024).",
    )
    parser.add_argument(
        "--rebuild-full",
        action="store_true",
        help="Rebuild full Stage 1 corpus (~2-4 GB) directly on Colab instead of uploading medium shards.",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Leave the Colab VM running after completion instead of calling `colab stop`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Local directory to store downloaded checkpoints, plots, and executed notebook.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build bundle and print commands without allocating a Colab VM.",
    )
    args = parser.parse_args()

    run_stage1_on_colab(
        gpu=args.gpu,
        session=args.session,
        target_epochs=args.target_epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        rebuild_full=args.rebuild_full,
        keep_session=args.keep_session,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
