from __future__ import annotations

import hashlib
import json
import random
import struct
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch import Tensor

from wisp.coding.baseline import baseline_grid
from wisp.coding.framing import CAPACITY
from wisp.coding.people import encode_people, iter_people, locate
from wisp.image import resize, tensor
from wisp.io import digest, rows, write_json
from wisp.models.store import Models
from wisp.types import Detection, Shape

type Job = tuple[str, int]


def image_hash(frame: Image.Image) -> str:
    """Use canonical RGB bytes and dimensions to recognize exact duplicates."""

    return hashlib.sha256(struct.pack(">II", *frame.size) + frame.tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class Dataset:
    """Access normalized images, source-only detections and the historical split in CSV order."""

    root: Path
    extra: Path | None = None

    def image(self, key: str, size: int = 192) -> Image.Image:
        """Read a source frame at the requested long edge using the release resampler."""

        folder = self.extra if key.startswith("n") else self.root / "images"
        if folder is None or not key.isalnum():
            raise ValueError(f"Invalid sample key {key!r}.")
        with Image.open(folder / f"{key}.png") as image:
            return resize(image, size)

    def poses(self, key: str) -> list[Detection]:
        """Read cached detections expressed in the native output coordinates."""

        folder = self.extra if key.startswith("n") else self.root / "poses"
        if folder is None or not key.isalnum():
            raise ValueError(f"Missing detection path for {key!r}.")

        return json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))

    def split(self, *, validation: bool = False) -> list[Job]:
        """Preserve the original index-based development holdout and per-image budgets."""

        samples = [
            (row["id"], int(row["budget"]))
            for row in rows(self.root / "split.csv")
            if row["split"] in {"train", "validation"}
        ]
        held = samples[::11]
        fit = [pair for pair in samples if int(pair[0][1:]) % 11]
        if {k for k, _ in held} & {k for k, _ in fit} or len(fit) + len(held) != len(samples):
            raise ValueError("Unexpected release split order.")

        return held if validation else fit

    def jobs(self, all_rates: bool) -> list[Job]:
        """Expand optional training-only data without leaking archive images into the split."""

        tasks = self.split()
        if all_rates:
            tasks = [(k, b) for k, _ in tasks for b in CAPACITY]
        if self.extra is not None:
            manifest = json.loads((self.extra / "manifest.json").read_text(encoding="utf-8"))
            for item in manifest:
                key = item["id"]
                if not key.isalnum() or not key.startswith("n"):
                    raise ValueError("Invalid extension key.")
                for suffix in ("png", "json"):
                    if digest(self.extra / f"{key}.{suffix}") != item[suffix]:
                        raise ValueError(f"Extension changed for {key}.")
                tasks.extend((key, b) for b in CAPACITY)

        return tasks

    def extend(self, manifest: Path, target: Path, models: Models) -> Dataset:
        """Snapshot private training images and detections within a new run, retaining event IDs."""

        original = {
            image_hash(self.image(p.stem, 512)) for p in (self.root / "images").glob("*.png")
        }
        target.mkdir(parents=True, exist_ok=False)
        records = []
        for index, row in enumerate(rows(manifest)):
            event = row["event"].strip()
            if not event or row["split"] != "train":
                raise ValueError("Every extra photo must have an event and a train split.")
            with Image.open(manifest.parent / row["path"]) as source:
                image = resize(source, 512)
            identity = image_hash(image)
            if identity in original or min(resize(image).size) < 48:
                raise ValueError(f"Duplicate or narrow image at manifest row {index + 2}.")
            original.add(identity)
            key = f"n{index:06d}"
            photo = target / f"{key}.png"
            poses = target / f"{key}.json"
            image.save(photo)
            write_json(poses, locate(models, image))
            records.append(
                {
                    "id": key,
                    "event": event,
                    "rgb_sha256": identity,
                    "png": digest(photo),
                    "json": digest(poses),
                }
            )
        if not records:
            raise ValueError("Empty training extension.")
        write_json(target / "manifest.json", records)

        return Dataset(self.root, target)

    def crop(
        self, job: Job, epoch: int, whole: bool, rng: random.Random
    ) -> tuple[Tensor, Tensor, bytes, Shape]:
        """Crop at the full-frame token density and remap only people whose head remains visible."""

        key, budget = job
        reference = tensor(self.image(key))
        frame = tensor(self.image(key, 320))
        height, width = reference.shape[2:]
        grid = baseline_grid((width, height), CAPACITY[budget])
        geometry = encode_people(self.poses(key), (height, width), 6)
        if whole:
            return frame, reference, geometry, grid
        side = min(10, *grid)
        w = max(48, round(width * side / grid[0]))
        h = max(48, round(height * side / grid[1]))
        if geometry and epoch % 2 == 0:
            x, y, u, v, _ = rng.choice(list(iter_people(geometry)))
            left = min(width - w, max(0, (x + u - w) // 2))
            top = min(height - h, max(0, (y + v - h) // 2))
        else:
            left = rng.randint(0, width - w)
            top = rng.randint(0, height - h)
        frame = frame[
            :,
            :,
            round(top * frame.size(2) / height) : round((top + h) * frame.size(2) / height),
            round(left * frame.size(3) / width) : round((left + w) * frame.size(3) / width),
        ]
        small = reference[:, :, top : top + h, left : left + w]
        people = bytearray()
        for x, y, u, v, r in iter_people(geometry):
            if left <= x < left + w and top <= y < top + h:
                people.extend(
                    (
                        x - left,
                        y - top,
                        max(0, min(w - 1, u - left)),
                        max(0, min(h - 1, v - top)),
                        r,
                    )
                )

        return frame, small, bytes(people), (side, side)
