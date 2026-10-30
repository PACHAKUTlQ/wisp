from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import torch

from wisp.coding.entropy import compress
from wisp.config import Config
from wisp.io import write_rows
from wisp.models.entropy import Checkerboard
from wisp.training.tokens import Example, examples


@dataclass(frozen=True, slots=True)
class Measurement:
    """Account for one final grid with a shared rANS state and a single length prefix."""

    id: str
    source: str
    budget: int
    tokens: int
    anchor_bits: float
    other_bits: float
    rans_bytes: int
    selected_bytes: int
    compressed: bool
    encode_ms: float
    decode_ms: float
    rans_decode_ms: float


def measure(model: Checkerboard, item: Example) -> Measurement:
    """Time CPU VQ operations and verify the proposed compressed grid even when raw wins."""

    raw = item.raw
    start = perf_counter_ns()
    trial = compress(raw, item.side, model)
    selected = trial.choose(raw)
    encoded = perf_counter_ns()
    restored = trial.stream.decode(item.side, model)
    decoded = perf_counter_ns()
    if restored.numpy().tobytes() != raw.data:
        raise ValueError(f"VQ mismatch for {item.sample.id} at {item.budget} bytes.")
    rans_ms = (decoded - encoded) / 1e6
    decode_ms = rans_ms
    if not selected.compressed:
        before = perf_counter_ns()
        selected.decode(item.side, None)
        decode_ms = (perf_counter_ns() - before) / 1e6

    return Measurement(
        item.sample.id,
        item.sample.source,
        item.budget,
        raw.cost,
        trial.anchor_bits,
        trial.other_bits,
        trial.stream.cost,
        selected.cost,
        selected.compressed,
        (encoded - start) / 1e6,
        decode_ms,
        rans_ms,
    )


def summarize(items: list[Measurement]) -> dict[str, int | float]:
    """Pool bit counts by token and latencies by packet, including the cost of rejected trials."""

    count = len(items)
    tokens = sum(m.tokens for m in items)
    anchors = sum((m.tokens + 1) // 2 for m in items)
    first = sum(m.anchor_bits for m in items)
    second = sum(m.other_bits for m in items)
    used = sum(m.selected_bytes for m in items)

    return {
        "packets": count,
        "tokens": tokens,
        "anchor_bpt": first / anchors,
        "non_anchor_bpt": second / (tokens - anchors),
        "cdf_bpt": (first + second) / tokens,
        "rans_bpt": 8 * sum(m.rans_bytes for m in items) / tokens,
        "actual_bpt": 8 * used / tokens,
        "saved_bytes": tokens - used,
        "saved_per_packet": (tokens - used) / count,
        "entropy_fraction": sum(m.compressed for m in items) / count,
        "encode_ms": sum(m.encode_ms for m in items) / count,
        "decode_ms": sum(m.decode_ms for m in items) / count,
        "rans_decode_ms": sum(m.rans_decode_ms for m in items) / count,
    }


@torch.no_grad()
def evaluate_rate(config: Config, run: str) -> Path:
    """Measure deployed integer coding on untouched validation grids by source and budget."""

    output = config.run(run)
    model = Checkerboard.load(output / "models/entropy.pt")
    groups: dict[tuple[str, int], list[Measurement]] = defaultdict(list)
    records: list[dict[str, object]] = []
    for index, item in enumerate(examples(config, run, "validation"), 1):
        if index == 1:
            measure(model, item)
        result = measure(model, item)
        for source in (result.source, "all"):
            for budget in (result.budget, 0):
                groups[source, budget].append(result)
        records.append(
            {
                **asdict(result),
                "actual_bpt": 8 * result.selected_bytes / result.tokens,
                "saved_bytes": result.tokens - result.selected_bytes,
            }
        )
        if index % 50 == 0:
            print(f"Measured {index} validation grids", flush=True)

    write_rows(output / "rate.csv", records)
    target = output / "rate-summary.csv"
    write_rows(
        target,
        [
            {"source": source, "budget": budget or "all", **summarize(items)}
            for (source, budget), items in sorted(groups.items())
        ],
    )

    return target
