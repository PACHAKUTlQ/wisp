from __future__ import annotations

import json
import random
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from wisp.coding.analysis import plan, select_grid
from wisp.coding.entropy import SideInfo, TokenStream
from wisp.coding.framing import CAPACITY
from wisp.config import Config
from wisp.dataset import ImageDataset, Sample, Split
from wisp.image import resize, tensor
from wisp.io import rows, write_json, write_rows
from wisp.models.store import Models

from .data import FieldDataset

SOURCES = ("lhq", "flood", "wildfire")


@dataclass(frozen=True, slots=True)
class Example:
    """One cached discrete grid and its transmitted conditioning fields."""

    sample: Sample
    budget: int
    side: SideInfo
    raw: TokenStream


def subset(
    data: ImageDataset, counts: Sequence[int], validation_limit: int | None, seed: int
) -> list[Sample]:
    """Sample training images independently by source and retain a disjoint validation split."""

    result: list[Sample] = []
    for source, count in zip(SOURCES, counts, strict=True):
        rng = random.Random(f"{seed}:{source}")
        train = data.select("train", source=source)
        validation = data.select("validation", source=source)
        rng.shuffle(train)
        rng.shuffle(validation)
        result.extend(train[:count])
        result.extend(validation[:validation_limit])

    return result


@torch.no_grad()
def cache_image(data: FieldDataset, sample: Sample, destination: Path) -> None:
    """Cache all deployed grids plus one pre-refinement and one varied training grid."""

    models = data.models
    frame = data.image(sample.id, 512)
    reference = tensor(resize(frame))
    size = reference.size(-2), reference.size(-1)
    detections = data.poses(sample.id)
    rng = random.Random(f"{models.config.training.seed}:{sample.id}")
    extra = rng.choice(tuple(CAPACITY))
    records: list[dict[str, object]] = []

    def store(budget: int, kind: str, ids: torch.Tensor, geometry: bytes, controls: bytes) -> None:
        """Store only integer fields, retaining the actual grid shape for each variant."""

        raw = TokenStream.raw(ids)
        records.append(
            {
                "budget": budget,
                "kind": kind,
                "height": size[0],
                "width": size[1],
                "rows": raw.shape[0],
                "cols": raw.shape[1],
                "geometry": geometry.hex(),
                "controls": controls.hex(),
                "tokens": raw.data.hex(),
            }
        )

    for budget in CAPACITY:
        grid, geometry = plan(reference, detections, budget)
        result = select_grid(
            models, models.joint, frame, reference, grid, geometry, models.config.passes
        )
        store(budget, "final", result.indices, geometry, result.controls)
        if sample.split != "train" or budget != extra:
            continue
        if not torch.equal(result.initial, result.indices):
            store(budget, "initial", result.initial, geometry, result.controls)
        factor = rng.uniform(0.85, 1.15)
        width, height = (min(60, max(5, round(length * factor))) for length in grid)
        if (width, height) != grid:
            varied = select_grid(
                models, models.joint, frame, reference, (width, height), geometry, 0
            )
            store(budget, "varied", varied.indices, geometry, varied.controls)

    write_rows(destination, records)


def cache_tokens(
    config: Config,
    run: str,
    *,
    base_run: str | None,
    dataset: Path | None,
    counts: Sequence[int],
    validation_limit: int | None,
    shard_index: int = 0,
    shard_count: int = 1,
) -> Path:
    """Cache a deterministic partition of the selected images, skipping completed grids."""

    invalid_limit = validation_limit is not None and validation_limit < 1
    if min(counts) < 0 or not sum(counts) or invalid_limit:
        raise ValueError("Expected training counts and a positive validation limit.")
    if not 0 <= shard_index < shard_count:
        raise ValueError("Expected 0 <= shard index < shard count.")

    output = config.run(run)
    if shard_count > 1 and not (output / "settings.json").is_file():
        raise ValueError("Initialize the cache run once before starting parallel shards.")

    manifest = dataset or config.assets / "datasets/field/manifest.csv"
    options = {
        "mode": "entropy",
        "dataset": str(manifest.resolve()),
        "base": base_run,
        "counts": list(counts),
        "validation_limit": validation_limit,
        "seed": config.training.seed,
        "passes": config.passes,
    }
    settings = output / "settings.json"
    selection = output / "subset.csv"
    if output.exists():
        if not settings.is_file() or json.loads(settings.read_text(encoding="utf-8")) != options:
            raise ValueError("Use a new run name or the original cache settings.")
    else:
        source = Models(config, base_run).active
        images = ImageDataset(config.assets, manifest)
        samples = subset(images, counts, validation_limit, config.training.seed)
        if {sample.split for sample in samples} != {"train", "validation"}:
            raise ValueError("Entropy fitting requires both training and validation images.")
        (output / "models").mkdir(parents=True)
        for name in ("joint.pt", "contours.pt"):
            shutil.copyfile(source / name, output / "models" / name)
        shutil.copyfile(manifest, output / "dataset.csv")
        write_rows(selection, [asdict(sample) for sample in samples])
        write_json(settings, options)

    data = FieldDataset.load(Models(config, run), selection)
    samples = list(data.images)[shard_index::shard_count]
    pending = [
        sample for sample in samples if not (output / "tokens" / f"{sample.id}.csv").is_file()
    ]
    completed = len(samples) - len(pending)
    prefix = f"[{shard_index + 1}/{shard_count}]"

    print(
        f"{prefix} Cached {completed}/{len(samples)} images, {len(pending)} remaining",
        flush=True,
    )

    for index, sample in enumerate(pending, completed + 1):
        cache_image(data, sample, output / "tokens" / f"{sample.id}.csv")
        if index % 25 == 0 or index == len(samples):
            print(f"{prefix} Cached {index}/{len(samples)} images", flush=True)

    return selection


def examples(config: Config, run: str, split: Split) -> Iterator[Example]:
    """Read the selected partition without initializing the detector, renderer or backbone."""

    root = config.run(run)
    for row in rows(root / "subset.csv"):
        if row["split"] != split:
            continue
        sample = Sample.from_row(row)
        for entry in rows(root / "tokens" / f"{sample.id}.csv"):
            size = int(entry["height"]), int(entry["width"])
            shape = int(entry["rows"]), int(entry["cols"])
            side = SideInfo(
                size, bytes.fromhex(entry["geometry"]), bytes.fromhex(entry["controls"])
            )
            raw = TokenStream(shape, bytes.fromhex(entry["tokens"]))

            yield Example(sample, int(entry["budget"]), side, raw)
