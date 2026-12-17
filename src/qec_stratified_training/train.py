"""Fixed-update-budget fresh-sample training loop for low-noise neural QEC decoders."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .circuits import SCENES, load_scene_layout, load_scene_quota
from .evaluate import evaluate_neural_decoder
from .io import atomic_write_json, load_shard
from .model import build_decoder, count_parameters
from .stratified import sample_natural_dem, sample_stratified_block

LR_MAX = 3e-4
LR_MIN = 3e-5
LR_WARMUP_STEPS = 1_000
LR_HORIZON_STEPS = 200_000


def cosine_warmup_lr(
    step: int,
    *,
    lr_max: float = LR_MAX,
    lr_min: float = LR_MIN,
    warmup_steps: int = LR_WARMUP_STEPS,
    horizon_steps: int = LR_HORIZON_STEPS,
) -> float:
    """Exact paper learning-rate schedule: 1k linear warmup + 200k cosine decay."""
    if step < 0:
        raise ValueError("step must be nonnegative")
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    clamped = min(step, horizon_steps)
    progress = (clamped - warmup_steps) / max(1, horizon_steps - warmup_steps)
    return lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, *, gamma: float = 2.0) -> torch.Tensor:
    """Focal loss (gamma=2) normalized to match equal-weight BCE gradient scale at logit=0."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    scale = 2.0 ** gamma  # align zero-logit gradient magnitude with standard BCE
    return (scale * ((1.0 - pt) ** gamma) * bce).mean()


def train_decoder(
    scene_name: str,
    *,
    mode: str = "regmix",
    fixed_q: float | None = None,
    quota_weights: np.ndarray | None = None,
    steps: int = 10_000,
    batch_size: int = 256,
    block_steps: int = 1_000,
    eval_every: int = 5_000,
    seed: int = 0,
    loss_name: str = "bce",
    head_activation: str = "gelu",
    test_npz: str | Path | None = None,
    eval_shots: int | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a 3D-CNN decoder under a fixed optimizer-update budget with fresh samples."""
    spec = SCENES[scene_name]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = build_decoder(scene_name, head_activation=head_activation, seed=seed).to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR_MAX, weight_decay=1e-4)

    if mode == "regmix":
        target_layout = load_scene_layout(scene_name)
        weights = (
            np.asarray(quota_weights, dtype=np.float64)
            if quota_weights is not None
            else np.asarray(load_scene_quota(scene_name)["weights"], dtype=np.float64)
        )
    elif mode == "natural":
        target_layout = load_scene_layout(scene_name)
        weights = None
    elif mode == "fixed_q":
        if fixed_q is None:
            raise ValueError("fixed_q must be specified when mode='fixed_q'")
        target_layout = load_scene_layout(scene_name, noise=float(fixed_q))
        weights = None
    else:
        raise ValueError(f"Unsupported training mode {mode!r}; choose 'regmix', 'natural', or 'fixed_q'")

    test_data = load_shard(test_npz) if test_npz is not None else None
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()
    step = 0
    block_idx = 0

    while step < steps:
        this_block_steps = min(block_steps, steps - step)
        n_block = this_block_steps * batch_size
        block_seed = int(seed * 1_000_003 + block_idx * 97 + 17)
        if weights is not None:
            x_packed, y_np, _ = sample_stratified_block(target_layout, n_block, weights, block_seed)
        else:
            x_packed, y_np, _ = sample_natural_dem(target_layout, n_block, block_seed)
        x_np = np.unpackbits(x_packed, axis=1, count=spec.num_detectors, bitorder="little")

        net.train()
        running_loss = 0.0
        for b in range(this_block_steps):
            lr = cosine_warmup_lr(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            lo = b * batch_size
            hi = lo + batch_size
            xb = torch.as_tensor(x_np[lo:hi], dtype=torch.uint8, device=dev)
            yb = torch.as_tensor(y_np[lo:hi], dtype=torch.float32, device=dev)
            optimizer.zero_grad(set_to_none=True)
            logits = net(xb)
            if loss_name == "bce":
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            elif loss_name == "focal":
                loss = focal_bce_loss(logits, yb, gamma=2.0)
            else:
                raise ValueError(f"Unsupported loss {loss_name!r}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            step += 1

        block_idx += 1
        record: dict[str, Any] = {
            "step": step,
            "train_loss": running_loss / this_block_steps,
            "lr": cosine_warmup_lr(step - 1),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        if test_data is not None and (step % eval_every == 0 or step == steps):
            eval_res = evaluate_neural_decoder(
                net,
                test_data["x"],
                test_data["y"],
                test_data["k"],
                num_detectors=spec.num_detectors,
                max_shots=eval_shots,
                device=dev,
            )
            record["eval_ler"] = eval_res["ler"]
            record["eval_errors"] = eval_res["errors"]
            record["eval_shots"] = eval_res["num_shots"]
        history.append(record)

    summary = {
        "scene": scene_name,
        "mode": mode,
        "fixed_q": fixed_q,
        "loss": loss_name,
        "head_activation": head_activation,
        "num_parameters": count_parameters(net),
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "history": history,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"scene": scene_name, "head_activation": head_activation, "step": step, "state_dict": net.state_dict()},
            out / f"model_step{step}.pt",
        )
        atomic_write_json(out / "train_summary.json", summary)
    return summary
