from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from wisp.coding.analysis import generate
from wisp.coding.codec import choose
from wisp.coding.framing import pack, unpack
from wisp.config import Config
from wisp.device import DEVICE
from wisp.image import tensor, to_image
from wisp.io import write_rows
from wisp.models.joint import JointModel
from wisp.models.store import Models
from wisp.training.data import Dataset

from .metrics import directional, grad, metrics, unmatched


@torch.no_grad()
def validate(config: Config, run: str | None, *, feedback: bool) -> Path:
    """Compare initialization and trained weights on the holdout with optional packet corrections."""

    models = Models(config, run)
    data = Dataset(config.assets / "data")
    output = config.run(run) if run else config.runs / "frozen"
    _ = models.backbone, models.judge
    torch.manual_seed(config.training.seed)
    initial = JointModel(models).to(DEVICE).eval().requires_grad_(False)
    records: list[dict[str, object]] = []
    for key, budget in data.split(validation=True):
        reference = data.image(key)
        original = grad(reference)
        for name, model in (("init", initial), ("joint", models.joint)):
            draft = generate(
                models,
                data.image(key, 512),
                budget,
                data.poses(key),
                config.passes if feedback else 0,
                model,
            )
            image = to_image(draft.preview)
            extra: dict[str, object] = {}
            if feedback:
                candidate = choose(models, tensor(reference), budget, draft)
                session = 6_700_000_000 + 100_000 * budget + 100 * ord(key[0]) + int(key[1:])
                wire = pack(candidate.body, budget, session)
                if unpack(wire, budget, session) != candidate.body:
                    raise ValueError(f"Packet round trip failed for {key}.")
                folder = output / "development" / name / str(budget)
                folder.mkdir(exist_ok=True, parents=True)
                (folder / f"{key}.wire").write_bytes(wire)
                image = candidate.image
                image.save(folder / f"{key}.png")
                extra = {"changes": draft.changes, "wire": hashlib.sha256(wire).hexdigest()}
            quality = metrics(reference, image)
            received = grad(image)
            edges = directional(
                original,
                received,
                unmatched(received, original),
                unmatched(original, received),
                (0, 0, *image.size),
            )
            records.append(
                {
                    "id": key,
                    "budget": budget,
                    "model": name,
                    "vq": draft.indices.numel(),
                    "ssim": quality["ssim"],
                    "psnr": quality["psnr"],
                    "hf": quality["hf_corr"],
                    "f1": edges["dir_f1"],
                    "extra": edges["added"],
                    "miss": edges["missed"],
                    "rgb": hashlib.sha256(image.tobytes()).hexdigest(),
                    **extra,
                }
            )
    target = output / ("feedback.csv" if feedback else "validation.csv")
    write_rows(target, records)

    return target
