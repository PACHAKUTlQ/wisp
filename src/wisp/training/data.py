from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch import Tensor

from wisp.coding.baseline import baseline_grid
from wisp.coding.framing import CAPACITY
from wisp.coding.people import encode_people, iter_people, locate
from wisp.dataset import ImageDataset
from wisp.image import resize, tensor
from wisp.io import rows, write_json
from wisp.models.store import Models
from wisp.types import Detection, Shape

type Job = tuple[str, int]


@dataclass(frozen=True, slots=True)
class Dataset:
    """Provide release-compatible training samples and rate-conditioned crops."""

    root: Path

    def image(self, key: str, size: int = 192) -> Image.Image:
        """Read a release image at the requested long edge."""

        with Image.open(self.root / "images" / f"{key}.png") as image:
            return resize(image, size)

    def poses(self, key: str) -> list[Detection]:
        """Read release detections in native output coordinates."""

        path = self.root / "poses" / f"{key}.json"

        return json.loads(path.read_text(encoding="utf-8"))

    def split(self, *, validation: bool = False) -> list[Job]:
        """Reproduce the original release partition and its assigned budgets."""

        return [
            (row["id"], int(row["budget"]))
            for row in rows(self.root / "split.csv")
            if row["split"] in {"train", "validation"}
            and (int(row["id"][1:]) % 11 == 0) == validation
        ]

    def jobs(self, all_rates: bool) -> list[Job]:
        """Expand the training partition across the configured rate profiles."""

        tasks = self.split()
        if all_rates:
            return [(key, budget) for key, _ in tasks for budget in CAPACITY]

        return tasks

    def crop(
        self, job: Job, epoch: int, whole: bool, rng: random.Random
    ) -> tuple[Tensor, Tensor, bytes, Shape]:
        """Crop at the full-frame token density and remap only people whose head remains visible."""

        key, budget = job
        source = self.image(key, 512)
        reference = tensor(resize(source))
        frame = tensor(resize(source, 320))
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


@dataclass(frozen=True, slots=True)
class FieldDataset(Dataset):
    """Adapt a shared image manifest to the rate-conditioned training interface."""

    images: ImageDataset
    models: Models

    @classmethod
    def load(cls, models: Models, manifest: Path) -> FieldDataset:
        """Bind a manifest to the shared detection cache and active model workspace."""

        assets = models.config.assets
        images = ImageDataset(assets, manifest)

        return cls(assets / "datasets" / "field", images, models)

    def image(self, key: str, size: int = 192) -> Image.Image:
        """Read a reference derived from the canonical encoder input."""

        return self.images.image(key, size)

    def poses(self, key: str) -> list[Detection]:
        """Compute source detections on first access and share them across experiments."""

        path = self.root / "poses" / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        detections = locate(self.models, self.image(key, 512))
        write_json(path, detections)

        return detections

    def split(self, *, validation: bool = False) -> list[Job]:
        """Assign a stable, approximately uniform rate to each training image."""

        samples = self.images.select("validation" if validation else "train")
        budgets = tuple(CAPACITY)

        if validation:
            return [(sample.id, budget) for sample in samples for budget in budgets]

        return [(sample.id, budgets[int(sample.id[:8], 16) % len(budgets)]) for sample in samples]
