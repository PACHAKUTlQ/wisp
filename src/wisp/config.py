from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from wisp.coding.framing import CAPACITY


@dataclass(frozen=True, slots=True)
class Training:
    """Optimizer, data expansion and loss settings shared by training commands."""

    rates: dict[str, float]
    seed: int = 6724
    epochs: int = 1
    lr_scale: float = 0.25
    people: float = 1.0
    extra_fake: float = 0.0
    extra_miss: float = 0.0
    all_rates: bool = False
    checkpoint_interval: int = 1000
    contour_seed: int = 6733
    crop_seed: int = 108
    contour_steps: int = 850
    contour_lr: float = 0.0032

    def __post_init__(self) -> None:
        """Reject invalid schedules before a run directory is created."""

        if type(self.all_rates) is not bool:
            raise ValueError("Expected a boolean for all_rates.")
        if any(
            type(seed) is not int or not 0 <= seed < 2**64
            for seed in (self.seed, self.crop_seed, self.contour_seed)
        ):
            raise ValueError("Seeds must be unsigned 64-bit integers.")
        for count in (self.epochs, self.checkpoint_interval, self.contour_steps):
            if type(count) is not int or count < 1:
                raise ValueError("Expected positive training counts.")
        for value in (self.people, self.extra_fake, self.extra_miss):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Loss weights must be finite and nonnegative.")
        for rate in (self.lr_scale, self.contour_lr, *self.rates.values()):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("Learning rates must be positive and finite.")


@dataclass(frozen=True, slots=True)
class Config:
    """Resolved filesystem locations and defaults for a single workspace."""

    assets: Path
    runs: Path
    training: Training
    threads: int = 1
    budget: int = 1000
    passes: int = 2
    contour_share: float = 0.36
    vq: Literal["auto", "raw", "isolate"] = "auto"
    transform: Literal["auto", "off", "pre", "post", "saved"] = "auto"

    @classmethod
    def load(cls, path: Path = Path("config.json")) -> Config:
        """Resolve paths against the selected JSON file, including from another working directory."""

        data = json.loads(path.read_text(encoding="utf-8"))
        for name in ("assets", "runs"):
            data[name] = (path.resolve().parent / data.get(name, name)).resolve()
        try:
            data["training"] = Training(**data["training"])
            config = cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid settings in {path}: {exc}") from exc

        if config.vq not in ("auto", "raw", "isolate"):
            raise ValueError("Unknown VQ allocation mode.")

        if config.transform not in ("auto", "off", "pre", "post", "saved"):
            raise ValueError("Unknown transform mode.")

        if config.assets.is_relative_to(config.runs) or config.runs.is_relative_to(config.assets):
            raise ValueError("Asset and run directories must be separate.")

        if (
            type(config.budget) is not int
            or config.budget not in CAPACITY
            or not 0 < config.contour_share <= 1
        ):
            raise ValueError("Invalid budget or contour share.")

        if (
            type(config.threads) is not int
            or config.threads < 1
            or type(config.passes) is not int
            or config.passes < 0
        ):
            raise ValueError("Invalid thread count or number of refinement passes.")

        return config

    def run(self, name: str) -> Path:
        """Restrict run names to one directory below the configured output root."""

        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name == "frozen":
            raise ValueError("Invalid or reserved run name.")
        target = self.runs / name
        if target.is_symlink():
            raise ValueError("Run directories cannot be symbolic links.")

        return target
