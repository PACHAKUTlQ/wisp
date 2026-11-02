from __future__ import annotations

import gc
import hashlib
import multiprocessing
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import torch
from PIL import Image

from wisp.coding.codec import Codec
from wisp.coding.framing import unpack
from wisp.coding.packet import Packet
from wisp.config import Config
from wisp.device import DEVICE
from wisp.io import Row, digest, rows, write_json, write_rows
from wisp.training.data import Dataset, Job
from wisp.types import Box, Shape

from .archive import Entry, schedule
from .metrics import directional, grad, measure, metrics, residual_metrics, unmatched
from .perceptual import Distance

type Record = dict[str, int | str | float]


@dataclass(frozen=True, slots=True)
class Receipt:
    """Keep the decoder input limited to a packet, session parameters and output location."""

    packet: Path
    destination: Path
    budget: int
    session: int


def receive_all(config: Config, run: str | None, receipts: list[Receipt]) -> None:
    """Decode all packets in an isolated process with a fresh set of model objects."""

    torch.set_num_threads(config.threads)
    codec = Codec(config, run)
    for receipt in receipts:
        wire = receipt.packet.read_bytes()
        if len(wire) != receipt.budget:
            raise ValueError(f"Unexpected packet length for {receipt.packet}.")
        result = codec.decode(wire, receipt.session, budget=receipt.budget)
        result.image.save(receipt.destination)
        result.risk.save(str(receipt.destination) + ".risk.png")


def mapped_box(row: Row, original: Shape, display: Shape) -> Box:
    """Scale each half-open edge with the actual source and destination dimensions."""

    x, y, X, Y = [
        round(int(row[axis]) * dest / src)
        for axis, src, dest in zip(("x0", "y0", "x1", "y1"), original * 2, display * 2, strict=True)
    ]
    if not (0 <= x < X <= display[0] and 0 <= y < Y <= display[1]):
        raise ValueError(f"Invalid observation box for {row['id']}.")

    return x, y, X, Y


def scores(path: Path, method: str) -> dict[Job, Row]:
    """Select one archived method with exact photo and budget keys."""

    return {(r["id"], int(r["budget"])): r for r in rows(path) if r["method"] == method}


class Evaluator:
    """Measure independent full-image, target and environment scores against a fixed archive."""

    def __init__(self, assets: Path, *, archive: bool) -> None:
        """Read evaluation-only annotations after the decoding process has finished."""

        self.archive = archive
        self.data = Dataset(assets / "data")
        self.distance = Distance(assets / "models")
        self.targets = {
            r["id"]: r
            for name in ("history", "external", "fresh", "extra")
            for r in rows(self.data.root / f"{name}.csv")
        }
        self.nature = {r["id"]: r for r in rows(self.data.root / "nature.csv")}
        self.reference = scores(assets / "reference/scores.csv", "new")
        self.environment = scores(assets / "reference/nature.csv", "r67")

    def score(self, key: str, receipt: Receipt) -> Record:
        """Match native RGB hashes and scores, retaining each signed difference for paired reports."""

        budget = receipt.budget
        ref = self.data.image(key)
        dims = self.data.image(key, 512).size
        with Image.open(receipt.destination) as source:
            image = source.convert("RGB")
        if image.size != ref.size:
            raise ValueError(f"Unexpected output size for {key}.")
        original, received = grad(ref), grad(image)
        extra, miss = unmatched(received, original), unmatched(original, received)
        edges = directional(original, received, extra, miss, (0, 0, *ref.size))
        region = directional(
            original, received, extra, miss, mapped_box(self.targets[key], dims, ref.size)
        )
        nature = measure(ref, image, mapped_box(self.nature[key], dims, ref.size), original)
        quality = metrics(ref, image)
        lp = self.distance
        full = {
            "lpips": lp.distance(lp.feat(ref), lp.feat(image)),
            "ssim": quality["ssim"],
            "psnr": quality["psnr"],
            "hf": quality["hf_corr"],
            "f1": edges["dir_f1"] or 0,
            "roi": region["dir_f1"] or 0,
            "extra": edges["added"],
            "miss": edges["missed"],
            "roi_extra": region["added"],
            "roi_miss": region["missed"],
        }
        old = self.reference[key, budget]
        wire_data = receipt.packet.read_bytes()
        packet = Packet.parse(unpack(wire_data, budget, receipt.session))
        record: Record = {
            "id": key,
            "budget": budget,
            "job": receipt.session,
            "bytes": len(wire_data),
            **packet.allocation(),
            **residual_metrics(ref, image),
            "strict": int(self.nature[key]["strict"]),
        }
        if self.archive:
            rgb = hashlib.sha256(image.tobytes()).hexdigest()
            wire = digest(receipt.packet)
            record.update(
                wire_sha256=wire,
                rgb_sha256=rgb,
                same_rgb=int(rgb == old["rgb"]),
                same_wire=int(wire == old["wire"]),
            )
        local = {k: nature[k] for k in ("f1", "extra", "miss", "hf", "ssim", "psnr")}
        for label, values, baseline in (
            ("full", full, old),
            ("nature", local, self.environment[key, budget]),
        ):
            for metric, value in values.items():
                column = f"{label}_{metric}"
                record[column] = float(value)
                record[column + "_delta"] = float(value) - float(baseline[metric])

        return record


def summarize(records: list[Record]) -> dict[int, dict[str, float]]:
    """Average the per-receipt differences, restricting natural-scene means to the strict subset."""

    summary: dict[int, dict[str, float]] = {}
    for budget in sorted({int(r["budget"]) for r in records}):
        group = [r for r in records if r["budget"] == budget]
        tokens = sum(int(r["vq_tokens"]) for r in group)
        values: dict[str, float] = {
            "n": len(group),
            "vq_bpt": 8 * sum(int(r["vq"]) for r in group) / tokens,
            "vq_saved_per_packet": statistics.mean(int(r["vq_saved"]) for r in group),
            "entropy_fraction": statistics.mean(int(r["vq_compressed"]) for r in group),
            "padding_per_packet": statistics.mean(int(r["padding"]) for r in group),
            "transform_per_packet": statistics.fmean(int(r["transform"]) for r in group),
            "transform_fraction": statistics.fmean(int(r["transform"]) > 0 for r in group),
            **{
                name: statistics.fmean(float(r[name]) for r in group)
                for name in ("luma_mse", "chroma_mse", "lf_energy", "lf_mse")
            },
        }
        for flag in ("strict", "same_rgb", "same_wire"):
            if flag in group[0]:
                values[flag] = sum(int(r[flag]) for r in group)
        for key in group[0]:
            if key.endswith("_delta"):
                deltas = [
                    float(r[key]) for r in group if not key.startswith("nature_") or r["strict"]
                ]
                if deltas:
                    values[key] = statistics.mean(deltas)
        summary[budget] = values

    return summary


def compare(
    config: Config,
    run: str | None,
    *,
    archive: bool,
    ids: list[str] | None,
    budgets: list[int] | None,
    compatible: bool = False,
) -> Path:
    """Build a fresh output folder, replay selected receipts, then evaluate in schedule order."""

    if archive and (run or compatible):
        raise ValueError("Archive replay only accepts frozen packets.")
    selected = [
        entry
        for entry in schedule(config.assets)
        if (ids is None or entry.name in ids) and (budgets is None or entry.budget in budgets)
    ]
    if not selected or (ids and set(ids) - {entry.name for entry in selected}):
        raise ValueError("Unknown photo or missing budget in the release schedule.")
    root = config.run(run) if run else config.runs / "frozen"
    if run and not (root / "models").is_dir():
        raise FileNotFoundError(root)
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="archive-" if archive else "compare-", dir=root))
    receipts = prepare(config, run, output, selected, archive, compatible)
    if DEVICE.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pool.submit(receive_all, config, run, receipts).result()
    evaluator = Evaluator(config.assets, archive=archive)
    records = [evaluator.score(e.name, r) for e, r in zip(selected, receipts, strict=True)]
    write_rows(output / "scores.csv", records)
    write_json(output / "summary.json", summarize(records))
    if archive and any(
        not r["same_rgb"]
        or not r["same_wire"]
        or any(abs(float(v)) >= 1e-5 for k, v in r.items() if k.endswith("_delta"))
        for r in records
    ):
        raise ValueError(f"Archive differs from release. See {output / 'scores.csv'}.")

    return output


def prepare(
    config: Config,
    run: str | None,
    output: Path,
    selected: list[Entry],
    archive: bool,
    compatible: bool,
) -> list[Receipt]:
    """Generate packets or use the archived bytes without feeding photos to the receiver."""

    codec = Codec(config, run)
    data = Dataset(config.assets / "data")
    receipts = []
    for entry in selected:
        path = entry.packet
        if not archive:
            path = output / f"{entry.session}_{entry.budget}.wire"
            path.write_bytes(
                codec.encode(
                    data.image(entry.name, 512),
                    entry.session,
                    budget=entry.budget,
                    compatible=compatible,
                )
            )
        image = output / f"{entry.name}-{entry.budget}.png"
        receipts.append(Receipt(path, image, entry.budget, entry.session))

    return receipts
