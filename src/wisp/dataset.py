from __future__ import annotations

import hashlib
import random
import struct
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps

from wisp.image import resize
from wisp.io import rows, write_rows

type Split = Literal["train", "validation", "test"]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

HOLDOUTS = {
    "lhq": (200, 1000),
    "flood": (50, 200),
    "wildfire": (50, 200),
}


@dataclass(frozen=True, slots=True)
class Sample:
    """Describe one source image independently of its training rate and model."""

    id: str
    source: str
    path: str
    width: int
    height: int
    group: str
    split: Split

    @classmethod
    def from_row(cls, row: dict[str, str]) -> Sample:
        """Restore a typed sample from a dataset manifest."""

        split = row["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown dataset split {split!r}.")

        return cls(
            id=row["id"],
            source=row["source"],
            path=row["path"],
            width=int(row["width"]),
            height=int(row["height"]),
            group=row["group"],
            split=split,
        )


class ImageDataset:
    """Index shared source images using a prepared or experiment-specific manifest."""

    def __init__(self, assets: Path, manifest: Path) -> None:
        """Load sample metadata without decoding images or initializing neural models."""

        self.raw = assets / "raw"
        self.manifest = manifest
        samples = [Sample.from_row(row) for row in rows(manifest)]
        self.samples = {sample.id: sample for sample in samples}

        if len(self.samples) != len(samples):
            raise ValueError("Duplicate sample IDs in dataset manifest.")

        assignments: dict[str, Split] = {}
        for sample in samples:
            if assignments.setdefault(sample.group, sample.split) != sample.split:
                raise ValueError(f"Group {sample.group!r} spans multiple splits.")

    def __len__(self) -> int:
        """Return the number of unique images in the manifest."""

        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        """Iterate over samples in manifest order."""

        return iter(self.samples.values())

    def __getitem__(self, key: str) -> Sample:
        """Look up source metadata by stable image ID."""

        return self.samples[key]

    def select(
        self,
        split: Split | None = None,
        *,
        source: str | None = None,
    ) -> list[Sample]:
        """Select images by partition and optional source without expanding rate profiles."""

        return [
            sample
            for sample in self
            if (split is None or sample.split == split)
            and (source is None or sample.source == source)
        ]

    def path(self, key: str) -> Path:
        """Resolve an image against the shared raw dataset directory."""

        return self.raw / self[key].path

    def original(self, key: str) -> Image.Image:
        """Decode an orientation-corrected RGB image at its original resolution."""

        with Image.open(self.path(key)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def image(self, key: str, size: int = 512) -> Image.Image:
        """Produce the canonical encoder input or a reference derived from that input."""

        with Image.open(self.path(key)) as image:
            frame = resize(image, 512)

        return frame if size == 512 else resize(frame, size)

    def summary(self) -> dict[str, dict[str, int]]:
        """Count independent images by source and partition."""

        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for sample in self:
            counts[sample.source][sample.split] += 1

        return {
            source: {split: count[split] for split in ("train", "validation", "test")}
            for source, count in sorted(counts.items())
        }


def image_id(image: Image.Image) -> str:
    """Identify identical decoded RGB images independently of names and container metadata."""

    digest = hashlib.blake2b(digest_size=16)
    digest.update(struct.pack(">II", *image.size))
    digest.update(image.tobytes())

    return digest.hexdigest()


def scan(raw: Path, source: str, groups: dict[str, str]) -> Iterator[Sample]:
    """Discover source images recursively and exclude unsupported aspect ratios."""

    root = raw / source
    if not root.is_dir():
        raise FileNotFoundError(root)

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        relative = path.relative_to(raw).as_posix()
        with Image.open(path) as image:
            frame = ImageOps.exif_transpose(image).convert("RGB")

        width, height = frame.size
        if min(width, height) * 4 < max(width, height):
            continue

        key = image_id(frame)

        yield Sample(
            id=key,
            source=source,
            path=relative,
            width=width,
            height=height,
            group=groups.get(relative, key),
            split="train",
        )


def partition(
    samples: list[Sample],
    validation: int,
    test: int,
    rng: random.Random,
) -> list[Sample]:
    """Assign whole scene groups to holdouts while preserving the requested source mix."""

    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group].append(sample)

    blocks = list(groups.values())
    rng.shuffle(blocks)

    result: list[Sample] = []
    remaining = {"test": test, "validation": validation}

    for block in blocks:
        split: Split = "train"
        if remaining["test"] > 0:
            split = "test"
            remaining["test"] -= len(block)
        elif remaining["validation"] > 0:
            split = "validation"
            remaining["validation"] -= len(block)

        result.extend(replace(sample, split=split) for sample in block)

    if not any(sample.split == "train" for sample in result):
        raise ValueError("Insufficient images for the requested holdout sizes.")

    return result


def prepare(
    assets: Path,
    *,
    seed: int = 6724,
    groups: Path | None = None,
) -> Path:
    """Build a reproducible manifest from shared images without copying or re-encoding them."""

    raw = assets / "raw"
    target = assets / "datasets" / "field" / "manifest.csv"
    assignments = {row["path"]: row["group"] for row in rows(groups)} if groups is not None else {}

    seen: set[str] = set()
    records: list[Sample] = []

    for source, (validation, test) in HOLDOUTS.items():
        samples: list[Sample] = []
        duplicates = 0

        for sample in scan(raw, source, assignments):
            if sample.id in seen:
                duplicates += 1
                continue

            seen.add(sample.id)
            samples.append(sample)

            if len(samples) % 1000 == 0:
                print(f"{source}: {len(samples):,} images", flush=True)

        rng = random.Random(f"{seed}:{source}")
        records.extend(partition(samples, validation, test, rng))
        print(f"{source}: {len(samples):,} unique, {duplicates:,} duplicates", flush=True)

    records.sort(key=lambda sample: sample.id)

    group_splits: dict[str, Split] = {}
    for sample in records:
        if group_splits.setdefault(sample.group, sample.split) != sample.split:
            raise ValueError(f"Group {sample.group!r} spans multiple source partitions.")

    write_rows(target, [asdict(sample) for sample in records])

    return target
