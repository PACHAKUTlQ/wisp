from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from wisp.coding.analysis import generate, redraw
from wisp.coding.codec import Codec, choose_scene
from wisp.coding.framing import CAPACITY, pack
from wisp.coding.packet import Packet
from wisp.config import Config
from wisp.device import DEVICE
from wisp.image import resize, tensor, to_image
from wisp.io import write_rows
from wisp.training.data import FieldDataset
from wisp.training.tokens import examples
from wisp.types import Baseline

from .metrics import directional, grad, metrics, residual_metrics, unmatched
from .perceptual import Distance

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
    cached: bool = False,
) -> Path:
    """Evaluate an experiment on its fixed holdout across all supported packet budgets."""

    output = config.run(run)
    codec = Codec(config, run)
    models = codec.models
    if cached and (not feedback or split != "validation"):
        raise ValueError("Cached grids are available for validation feedback only.")
    manifest = output / ("subset.csv" if cached else "dataset.csv")
    data = FieldDataset.load(models, manifest)
    samples = data.images.select(split, source=source)

    if limit is not None:
        if limit < 1:
            raise ValueError("Image limit must be positive.")
        samples = samples[:limit]

    if not samples:
        raise ValueError("No images match the requested evaluation selection.")

    mode = "feedback" if feedback else "preview"
    folder = output / "evaluation" / split / mode
    if feedback:
        folder = folder / ("cached" if cached else "live") / config.vq / config.transform
    cache = (
        {(e.sample.id, e.budget): e for e in examples(config, run, "validation")} if cached else {}
    )
    distance = Distance(config.assets / "models") if feedback else None
    records: list[dict[str, object]] = []

    for index, sample in enumerate(samples, start=1):
        key = sample.id
        frame = data.image(key, 512)
        reference = resize(frame)
        original = grad(reference)
        detections = [] if cached else data.poses(key)
        features = distance.feat(reference) if distance else []
        pixels = reference.width * reference.height

        for budget in CAPACITY:
            changes: int | None = None
            scene: Baseline
            if cached:
                item = cache[key, budget]
                side = item.side
                indices = item.raw.decode(side, None).to(DEVICE)
                preview = redraw(models, indices, side.size, side.geometry, side.controls)
                scene = indices, preview, side.geometry, side.controls
            else:
                passes = config.passes if feedback else 0
                draft = generate(models, frame, budget, detections, passes)
                scene = draft.indices, draft.preview, draft.geometry, draft.controls
                if feedback:
                    changes = draft.changes

            packet_bytes: int | None = None
            packet: Packet | None = None
            if feedback:
                body = choose_scene(models, tensor(reference), budget, scene).body
                session = (int(key[:12], 16) << 16) | budget
                packet = Packet.parse(body)
                wire = pack(body, budget, session)
                packet_bytes = len(wire)
                image = codec.decode(wire, session, budget=budget).image

                destination = folder / str(budget)
                destination.mkdir(parents=True, exist_ok=True)
                (destination / f"{key}.wire").write_bytes(wire)
                image.save(destination / f"{key}.png")
            else:
                image = to_image(scene[1])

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
                        else {"vq": None, "vq_tokens": scene[0].numel()}
                    ),
                    **residual_metrics(reference, image),
                    "lpips": (
                        distance.distance(features, distance.feat(image)) if distance else None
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
