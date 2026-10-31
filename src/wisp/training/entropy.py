from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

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
type Groups = dict[Shape, Pair]
type Batch = tuple[Tensor, Tensor, Tensor]
type Step = list[Batch]


def control_levels(checkpoint: Path) -> Tensor:
    """Quantize the frozen sampler's density levels for both ends of the codec."""

    strength = torch.load(checkpoint, map_location="cpu", weights_only=True)["mass"][0]
    levels = torch.arange(4, dtype=torch.float64) - 1.5

    return ((levels * strength).exp() * 4096).round().clamp_min(1).int()


def load_groups(config: Config, run: str, split: Split, control_mass: Tensor) -> Groups:
    """Pack equal-sized grids into contiguous tensors resident on the execution device."""

    grouped: dict[Shape, list[Pair]] = defaultdict(list)
    for item in examples(config, run, split):
        side = item.side.planes(item.raw.shape, control_mass).short()
        ids = item.raw.decode(item.side, None)
        grouped[item.raw.shape].append((side, ids))

    groups: Groups = {}
    for shape, pairs in grouped.items():
        planes, indices = zip(*pairs, strict=True)
        side = torch.stack(planes).to(DEVICE, dtype=torch.float32)
        ids = torch.stack(indices).to(DEVICE, dtype=torch.long)
        groups[shape] = side.div_(SCALE), ids

    return groups


def batches(
    groups: Groups,
    size: int,
    rng: random.Random | None,
) -> Iterator[Step]:
    """Shuffle grids within each shape and combine partial batches into optimizer steps."""

    chunks: list[Batch] = []
    for side, ids in groups.values():
        count = ids.size(0)
        if rng is None:
            order = torch.arange(count, device=ids.device)
        else:
            order = torch.randperm(count, device=ids.device)

        chunks.extend((side, ids, index) for index in order.split(size))

    if rng is not None:
        rng.shuffle(chunks)

    step: Step = []
    count = 0
    for chunk in chunks:
        if count >= size:
            yield step
            step = []
            count = 0
        step.append(chunk)
        count += chunk[2].numel()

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
            count = sum(index.numel() * ids.size(1) * ids.size(2) for _, ids, index in step)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            for side, indices, index in step:
                planes = side.index_select(0, index)
                ids = indices.index_select(0, index)
                logits = model(planes, ids)
                loss = F.cross_entropy(logits, ids, reduction="sum") / math.log(2)

                if optimizer is not None:
                    (loss / count).backward()
                total += loss.detach()

            tokens += count
            if optimizer is not None:
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()

    return float(total) / tokens


def train_entropy(
    config: Config,
    run: str,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Path:
    """Fit the categorical model and export the best validation checkpoint."""

    if min(epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive training settings.")

    output = config.run(run)
    target = output / "models/entropy.pt"
    levels = control_levels(output / "models/joint.pt")

    start = perf_counter()
    train = load_groups(config, run, "train", levels)
    validation = load_groups(config, run, "validation", levels)

    train_count = sum(ids.size(0) for _, ids in train.values())
    validation_count = sum(ids.size(0) for _, ids in validation.values())
    train_tokens = sum(ids.numel() for _, ids in train.values())

    print(
        f"Loaded {train_count:,} training grids and "
        f"{validation_count:,} validation grids in {perf_counter() - start:.1f}s",
        flush=True,
    )
    print(
        f"Training shapes: {len(train)} | Tokens: {train_tokens:,}",
        flush=True,
    )

    if DEVICE.type == "cuda":
        allocated = torch.cuda.memory_allocated(DEVICE) / 2**30
        print(f"Dataset and allocated tensors: {allocated:.2f} GiB", flush=True)

    seed = config.training.seed
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = Checkerboard(levels).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        fused=DEVICE.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    history: list[dict[str, object]] = []
    best = math.inf

    for number in range(1, epochs + 1):
        start = perf_counter()
        fit = epoch(model, train, batch_size, optimizer, rng)
        train_seconds = perf_counter() - start

        start = perf_counter()
        score = epoch(model, validation, batch_size)
        validation_seconds = perf_counter() - start

        if score < best:
            best = score
            with staged(target) as path:
                torch.save(model.integer_state(), path)
            with staged(output / "entropy-float.pt") as path:
                torch.save(model.state_dict(), path)

        throughput = train_tokens / train_seconds
        history.append(
            {
                "epoch": number,
                "lr": scheduler.get_last_lr()[0],
                "train_bpt": fit,
                "validation_bpt": score,
                "best_bpt": best,
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
                "tokens_per_second": throughput,
            }
        )
        write_rows(output / "entropy.csv", history)

        print(
            f"Epoch {number}/{epochs} | "
            f"train {fit:.4f} | validation {score:.4f} | best {best:.4f} bpt | "
            f"{train_seconds:.1f}s + {validation_seconds:.1f}s | "
            f"{throughput / 1e6:.2f}M tokens/s",
            flush=True,
        )
        scheduler.step()

    return target
