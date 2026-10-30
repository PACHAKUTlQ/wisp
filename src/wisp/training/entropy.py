from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator
from itertools import batched
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.config import Config
from wisp.dataset import Split
from wisp.device import DEVICE
from wisp.io import staged, write_rows
from wisp.models.entropy import SCALE, Checkerboard
from wisp.types import Shape

from .tokens import examples

type Pair = tuple[Tensor, Tensor]
type Groups = dict[Shape, list[Pair]]


def control_levels(checkpoint: Path) -> Tensor:
    """Quantize the frozen sampler's four density levels once for both ends of the codec."""

    strength = torch.load(checkpoint, map_location="cpu", weights_only=True)["mass"][0]
    levels = torch.arange(4, dtype=torch.float64) - 1.5

    return ((levels * strength).exp() * 4096).round().clamp_min(1).int()


def load_groups(config: Config, run: str, split: Split, control_mass: Tensor) -> Groups:
    """Materialize compact CPU tensors once and group grids by exact spatial dimensions."""

    groups: Groups = defaultdict(list)
    for item in examples(config, run, split):
        side = item.side.planes(item.raw.shape, control_mass).short()
        ids = item.raw.decode(item.side, None)
        groups[item.raw.shape].append((side, ids))

    return groups


def batches(groups: Groups, size: int, rng: random.Random | None) -> Iterator[list[list[Pair]]]:
    """Pack same-shape minibatches into optimizer steps without spatial padding or dropped tails."""

    chunks: list[list[Pair]] = []
    for pairs in groups.values():
        if rng is not None:
            rng.shuffle(pairs)
        chunks.extend(list(chunk) for chunk in batched(pairs, size, strict=False))
    if rng is not None:
        rng.shuffle(chunks)

    step: list[list[Pair]] = []
    count = 0
    for chunk in chunks:
        if count >= size:
            yield step
            step = []
            count = 0
        step.append(chunk)
        count += len(chunk)
    if step:
        yield step


def epoch(
    model: Checkerboard,
    groups: Groups,
    batch_size: int,
    optimizer: torch.optim.Optimizer | None = None,
    rng: random.Random | None = None,
) -> float:
    """Optimize token-weighted categorical cross entropy and report bits per token."""

    model.train(optimizer is not None)
    total = torch.zeros((), device=DEVICE, dtype=torch.float64)
    tokens = 0
    with torch.set_grad_enabled(optimizer is not None):
        for step in batches(groups, batch_size, rng):
            count = sum(ids.numel() for chunk in step for _, ids in chunk)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            for chunk in step:
                side, indices = zip(*chunk, strict=True)
                planes = torch.stack(side).to(DEVICE, dtype=torch.float32) / SCALE
                ids = torch.stack(indices).to(DEVICE, dtype=torch.long)
                logits = model(planes, ids)
                loss = F.cross_entropy(logits, ids, reduction="sum") / math.log(2)
                if optimizer is not None:
                    (loss / count).backward()
                total += loss.detach()
            tokens += count
            if optimizer is not None:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()

    return float(total) / tokens


def train_entropy(config: Config, run: str, *, epochs: int, batch_size: int, lr: float) -> Path:
    """Fit only the categorical model and export the lowest validation cross-entropy epoch."""

    if min(epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive training settings.")
    output = config.run(run)
    target = output / "models/entropy.pt"
    levels = control_levels(output / "models/joint.pt")
    train = load_groups(config, run, "train", levels)
    validation = load_groups(config, run, "validation", levels)
    seed = config.training.seed
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Checkerboard(levels).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history: list[dict[str, object]] = []
    best = math.inf
    for number in range(1, epochs + 1):
        fit = epoch(model, train, batch_size, optimizer, rng)
        score = epoch(model, validation, batch_size)
        if score < best:
            best = score
            with staged(target) as path:
                torch.save(model.integer_state(), path)
            with staged(output / "entropy-float.pt") as path:
                torch.save(model.state_dict(), path)
        history.append(
            {
                "epoch": number,
                "lr": scheduler.get_last_lr()[0],
                "train_bpt": fit,
                "validation_bpt": score,
                "best_bpt": best,
            }
        )
        write_rows(output / "entropy.csv", history)
        print(f"Epoch {number}/{epochs} train {fit:.4f} validation {score:.4f} bpt", flush=True)
        scheduler.step()

    return target
