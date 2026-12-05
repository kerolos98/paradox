"""Resumable GPU-first training for the reduced PARADOX Kaggle profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel

from paradox import PARADOX, PARADOXConfig


def load_manifest(token_path: Path) -> dict[str, Any]:
    manifest_path = token_path.with_name(token_path.name + ".json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"token manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "raw-token-stream":
        raise ValueError("unsupported token data format")
    return manifest


def training_settings(
    args: argparse.Namespace, world_size: int
) -> dict[str, Any]:
    return {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "world_size": world_size,
    }


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def get_batch(
    tokens: np.memmap,
    cursor: int,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    token_count = tokens.shape[0]
    stride = sequence_length - 1
    starts = (cursor + np.arange(batch_size) * stride) % token_count
    offsets = np.arange(sequence_length)
    indices = (starts[:, None] + offsets[None, :]) % token_count
    batch = np.asarray(tokens[indices], dtype=np.int64)
    next_cursor = int((cursor + batch_size * stride) % token_count)
    return torch.from_numpy(batch).to(device=device), next_cursor


def distributed_batch_cursors(
    cursor: int,
    rank: int,
    world_size: int,
    batch_size: int,
    sequence_length: int,
    token_count: int,
) -> tuple[int, int]:
    rank_stride = batch_size * (sequence_length - 1)
    batch_cursor = (cursor + rank * rank_stride) % token_count
    next_cursor = (cursor + world_size * rank_stride) % token_count
    return batch_cursor, next_cursor


def collect_rng_states(
    device: torch.device, world_size: int
) -> list[dict[str, torch.Tensor | None]]:
    state = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if world_size == 1:
        return [state]
    states: list[dict[str, torch.Tensor | None] | None] = [None] * world_size
    dist.all_gather_object(states, state)
    if any(rng_state is None for rng_state in states):
        raise RuntimeError("failed to gather RNG state from every worker")
    return [rng_state for rng_state in states if rng_state is not None]


def checkpoint_payload(
    model: PARADOX,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    data_cursor: int,
    config: PARADOXConfig,
    settings: dict[str, Any],
    manifest: dict[str, Any],
    tokenizer_sha256: str,
    rng_states: list[dict[str, torch.Tensor | None]],
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "data_cursor": data_cursor,
        "model_config": config.__dict__,
        "training_settings": settings,
        "tokens_sha256": manifest["tokens_sha256"],
        "tokenizer_sha256": tokenizer_sha256,
        "rng_states": rng_states,
        "torch_rng_state": rng_states[0]["torch"],
        "cuda_rng_state": rng_states[0]["cuda"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument(
        "--run-steps",
        type=int,
        help="maximum additional steps this session; omit to run to --steps",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.sequence_length < 2:
        raise ValueError("steps/batch-size must be positive and sequence-length >= 2")
    if args.run_steps is not None and args.run_steps <= 0:
        raise ValueError("run-steps must be positive when provided")
    if args.gradient_accumulation <= 0 or args.checkpoint_every <= 0:
        raise ValueError("gradient-accumulation and checkpoint-every must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("learning-rate must be positive and weight-decay nonnegative")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("invalid torchrun rank configuration")
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("multi-GPU training requires CUDA on every worker")
        if torch.cuda.device_count() < world_size:
            raise RuntimeError(
                f"torchrun requested {world_size} workers but only "
                f"{torch.cuda.device_count()} CUDA devices are visible"
            )
        if not 0 <= local_rank < torch.cuda.device_count():
            raise ValueError("LOCAL_RANK does not identify a visible CUDA device")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    elif torch.cuda.is_available():
        device = torch.device("cuda", 0)
    else:
        device = torch.device("cpu")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    manifest = load_manifest(args.tokens)
    if tokenizer.get_vocab_size() != manifest.get("vocab_size"):
        raise ValueError("tokenizer vocabulary size does not match the token manifest")
    if manifest["num_tokens"] < args.sequence_length:
        raise ValueError("token dataset must contain at least one full sequence")

    config = PARADOXConfig.kaggle_free(vocab_size=tokenizer.get_vocab_size())
    if args.sequence_length > config.max_position_embeddings:
        raise ValueError("sequence-length exceeds the Kaggle profile context limit")
    settings = training_settings(args, world_size)
    tokens = np.memmap(
        args.tokens,
        mode="r",
        dtype=np.dtype(manifest["dtype"]),
        shape=(manifest["num_tokens"],),
    )
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True
    model = PARADOX(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps
    )
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bfloat16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    step = 0
    data_cursor = 0
    if args.resume is not None:
        checkpoint = torch.load(
            args.resume, map_location="cpu", weights_only=True
        )
        if checkpoint["model_config"] != config.__dict__:
            raise ValueError("resume checkpoint model config does not match")
        checkpoint_settings = checkpoint["training_settings"]
        if "world_size" not in checkpoint_settings:
            checkpoint_settings = {**checkpoint_settings, "world_size": 1}
        if checkpoint_settings != settings:
            raise ValueError("resume training settings must match the checkpoint")
        if checkpoint["tokens_sha256"] != manifest["tokens_sha256"]:
            raise ValueError("resume token dataset differs from the checkpoint")
        if checkpoint["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError("resume tokenizer differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["step"]
        data_cursor = checkpoint["data_cursor"]
        rng_states = checkpoint.get("rng_states")
        if rng_states is None:
            rng_states = [
                {
                    "torch": checkpoint["torch_rng_state"],
                    "cuda": checkpoint["cuda_rng_state"],
                }
            ]
        if len(rng_states) != world_size:
            raise ValueError("resume checkpoint worker count does not match")
        torch.set_rng_state(rng_states[rank]["torch"])
        if device.type == "cuda" and rng_states[rank]["cuda"] is not None:
            torch.cuda.set_rng_state(rng_states[rank]["cuda"], device=device)

    training_model: torch.nn.Module = model
    if distributed:
        training_model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    model.train()
    session_end = args.steps
    if args.run_steps is not None:
        session_end = min(args.steps, step + args.run_steps)
    if rank == 0:
        print(
            f"device={device}, workers={world_size}, "
            f"parameters={config.estimated_parameter_count:,}, "
            f"step={step}/{args.steps}, this_session_until={session_end}"
        )
    for current_step in range(step, session_end):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for micro_step in range(args.gradient_accumulation):
            batch_cursor, data_cursor = distributed_batch_cursors(
                data_cursor,
                rank,
                world_size,
                args.batch_size,
                args.sequence_length,
                manifest["num_tokens"],
            )
            batch, _ = get_batch(
                tokens,
                batch_cursor,
                args.batch_size,
                args.sequence_length,
                device,
            )
            sync_context = (
                training_model.no_sync()
                if distributed and micro_step < args.gradient_accumulation - 1
                else nullcontext()
            )
            with sync_context:
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        _, loss = training_model(batch, labels=batch)
                else:
                    _, loss = training_model(batch, labels=batch)
                accumulated_loss += loss.detach().float().item()
                scaled_loss = loss / args.gradient_accumulation
                scaler.scale(scaled_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step = current_step + 1
        if (
            step % args.checkpoint_every == 0
            or step == args.steps
            or step == session_end
        ):
            rng_states = collect_rng_states(device, world_size)
            if rank == 0:
                atomic_save(
                    checkpoint_payload(
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        step,
                        data_cursor,
                        config,
                        settings,
                        manifest,
                        rng_states,
                    ),
                    checkpoint_path,
                )
            if distributed:
                dist.barrier()
        if step % 10 == 0 or step == 1 or step == session_end:
            mean_loss = accumulated_loss / args.gradient_accumulation
            if distributed:
                loss_sum = torch.tensor(mean_loss, device=device)
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                mean_loss = loss_sum.item() / world_size
            if rank == 0:
                print(
                    f"step={step}/{args.steps} loss={mean_loss:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"checkpoint={checkpoint_path}"
                )
    if rank == 0:
        if step == args.steps:
            print("Training target reached.")
        else:
            print(f"Session segment complete at step {step}/{args.steps}.")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
