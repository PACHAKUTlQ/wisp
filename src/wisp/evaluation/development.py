from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from wisp.coding.analysis import generate
from wisp.coding.codec import Codec, choose
from wisp.coding.framing import CAPACITY, pack
from wisp.coding.packet import Packet
from wisp.config import Config
from wisp.image import resize, tensor, to_image
from wisp.io import write_rows
from wisp.training.data import FieldDataset

from .metrics import directional, grad, metrics, unmatched

type EvaluationSplit = Literal["validation", "test"]


@torch.no_grad()
def validate(
    config: Config,
    run: str,
    *,
    feedback: bool,
    split: EvaluationSplit = "validation",
    source: str | None = None,
    limit: int | None = None,
) -> Path:
    """Evaluate an experiment on its fixed holdout across all supported packet budgets."""

    output = config.run(run)
    codec = Codec(config, run)
    models = codec.models
    data = FieldDataset.load(models, output / "dataset.csv")
    samples = data.images.select(split, source=source)

    if limit is not None:
        if limit < 1:
            raise ValueError("Image limit must be positive.")
        samples = samples[:limit]

    if not samples:
        raise ValueError("No images match the requested evaluation selection.")

    mode = "feedback" if feedback else "preview"
    folder = output / "evaluation" / split / mode
    if feedback and config.vq != "auto":
        folder = folder / config.vq
    records: list[dict[str, object]] = []

    for index, sample in enumerate(samples, start=1):
        key = sample.id
        frame = data.image(key, 512)
        reference = resize(frame)
        original = grad(reference)
        detections = data.poses(key)
        pixels = reference.width * reference.height

        for budget in CAPACITY:
            draft = generate(
                models,
                frame,
                budget,
                detections,
                config.passes if feedback else 0,
            )
            image = to_image(draft.preview)
            packet_bytes: int | None = None
            packet: Packet | None = None
            changes: int | None = None

            if feedback:
                candidate = choose(models, tensor(reference), budget, draft)
                session = (int(key[:12], 16) << 16) | budget
                packet = Packet.parse(candidate.body)
                wire = pack(candidate.body, budget, session)
                packet_bytes = len(wire)
                image = codec.decode(wire, session, budget=budget).image
                changes = draft.changes

                destination = folder / str(budget)
                destination.mkdir(parents=True, exist_ok=True)
                (destination / f"{key}.wire").write_bytes(wire)
                image.save(destination / f"{key}.png")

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
                    "source": sample.source,
                    "group": sample.group,
                    "split": split,
                    "width": reference.width,
                    "height": reference.height,
                    "budget": budget,
                    "packet_bytes": packet_bytes,
                    "bpp": 8 * packet_bytes / pixels if packet_bytes is not None else None,
                    **(
                        packet.allocation()
                        if packet
                        else {"vq": None, "vq_tokens": draft.indices.numel()}
                    ),
                    "ssim": quality["ssim"],
                    "psnr": quality["psnr"],
                    "hf": quality["hf_corr"],
                    "f1": edges["dir_f1"],
                    "extra": edges["added"],
                    "miss": edges["missed"],
                    "changes": changes,
                }
            )

        if index % 10 == 0 or index == len(samples):
            print(f"{mode}: {index}/{len(samples)} images", flush=True)

    suffix = source or "all"
    if limit is not None:
        suffix = f"{suffix}-{limit}"

    target = folder / f"{suffix}.csv"
    write_rows(target, records)

    return target
