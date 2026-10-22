from __future__ import annotations

from pathlib import Path

import numpy as np

from wisp.coding.framing import CAPACITY
from wisp.io import Row, rows, write_rows
from wisp.training.data import Job

from .comparison import scores

METRICS = ("lpips", "ssim", "psnr", "hf", "f1", "roi", "extra", "miss", "roi_extra", "roi_miss")
LOWER = {"lpips", "extra", "miss", "roi_extra", "roi_miss"}


def baselines(assets: Path) -> dict[str, dict[Job, Row]]:
    """Join the original method labels with historical coverage, preserving override order."""

    ref = assets / "reference"
    historical = assets / "data/baselines.csv"

    return {
        "R67": scores(ref / "scores.csv", "new"),
        "R66": scores(ref / "previous.csv", "new"),
        "R65": scores(ref / "prior.csv", "new") | scores(ref / "previous.csv", "prev"),
        "R64": scores(historical, "new") | scores(ref / "prior.csv", "old"),
        **{
            name: scores(historical, key)
            for key, name in (
                ("cod", "CoD+"),
                ("uf", "DCVC-UF"),
                ("hpcm", "HPCM"),
                ("glic", "GLIC"),
            )
        },
    }


def paired(assets: Path, table: Path, seed: int = 676743, repetitions: int = 5000) -> Path:
    """Bootstrap by photo so all matched budgets of the same image stay together in each draw."""

    if repetitions < 1:
        raise ValueError("Expected a positive bootstrap sample count.")
    rng = np.random.default_rng(seed)
    candidate: dict[Job, Row] = {}
    for row in rows(table):
        key = row["id"], int(row["budget"])
        if key in candidate or int(row["bytes"]) != key[1]:
            raise ValueError(f"Repeated or incorrectly sized receipt for {key}.")
        candidate[key] = {metric: row["full_" + metric] for metric in METRICS}
    report: list[dict[str, object]] = []
    for name, prior in baselines(assets).items():
        for budget in (*CAPACITY, 0):
            keys = sorted(
                k for k in prior.keys() & candidate.keys() if not budget or k[1] == budget
            )
            if not keys:
                continue
            labels, index = np.unique([k[0] for k in keys], return_inverse=True)
            draws = rng.integers(0, len(labels), (repetitions, len(labels)))
            counts = np.bincount(index)[draws].sum(1)
            for metric in METRICS:
                actual, original = [
                    np.array([float(t[k][metric]) for k in keys]) for t in (candidate, prior)
                ]
                delta = actual - original
                sign = -1 if metric in LOWER else 1
                distribution = np.bincount(index, weights=delta)[draws].sum(1) / counts
                low, high = np.quantile(distribution, [0.025, 0.975])
                direction = "uncertain"
                if len(labels) < 2:
                    direction = "insufficient"
                elif min(sign * low, sign * high) > 0:
                    direction = "gain"
                elif max(sign * low, sign * high) < 0:
                    direction = "loss"
                report.append(
                    {
                        "baseline": name,
                        "budget": budget,
                        "pairs": len(keys),
                        "photos": len(labels),
                        "metric": metric,
                        "smaller_better": int(sign < 0),
                        "candidate": actual.mean(),
                        "prior": original.mean(),
                        "delta": delta.mean(),
                        "lo95": low,
                        "hi95": high,
                        "wins": int((sign * delta > 0).sum()),
                        "ties": int((delta == 0).sum()),
                        "losses": int((sign * delta < 0).sum()),
                        "direction": direction,
                    }
                )
    if not report:
        raise ValueError("No pairs with a common image and budget.")
    output = table.with_name("paired.csv")
    write_rows(output, report)

    return output
