from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from wisp.coding.baseline import baseline_grid, uniform_features
from wisp.coding.color import restore, signal
from wisp.coding.compatibility import uniform_candidate
from wisp.coding.framing import CAPACITY
from wisp.config import Training
from wisp.device import DEVICE
from wisp.image import channels_last, tensor
from wisp.io import staged, write_rows
from wisp.models.contours import Contours, blend_mask, contour_costs, contour_distance
from wisp.models.store import Models

from .data import Dataset, Job


@torch.no_grad()
def rebuild_cache(dataset: Dataset, models: Models, job: Job, destination: Path) -> None:
    """Recompute only the three historical reconstructions consumed by contour fitting."""

    name, budget = job
    image = dataset.image(name, 512)
    size = dataset.image(name).size
    width, height = baseline_grid(size, CAPACITY[budget])
    _, draft = uniform_candidate(models, image, budget)
    predictions = {}
    for scale, key in ((0.78, "lo"), (1.19, "hi")):
        grid = round(width * scale), round(height * scale)
        indices = models.distances(uniform_features(models, image, grid)).argmin(-1)
        predictions[key] = models.prior.receive(indices, (size[1], size[0])).cpu().numpy()
    for folder, values in (("draft", {"p": draft.cpu().numpy()}), ("scales", predictions)):
        with staged(destination / folder / str(budget) / f"{name}.npz") as tmp:
            np.savez(tmp, **values)


def observations(data: Dataset, cache: Path) -> list[Tensor]:
    """Pair both scale predictions and the unscaled draft with their original target."""

    samples = []
    for name, budget in data.split():
        target = tensor(data.image(name))
        relative = Path(str(budget)) / f"{name}.npz"
        with (
            np.load(cache / "scales" / relative) as scales,
            np.load(cache / "draft" / relative) as draft,
        ):
            for array in (scales["lo"], scales["hi"], draft["p"]):
                prediction = torch.from_numpy(array).to(target.device)
                adjusted = restore(prediction, signal(target, prediction), 0.9)
                samples.append(torch.cat([adjusted, target], 1).cpu())

    return samples


def fit_contours(data: Dataset, cache: Path, output: Path, settings: Training) -> None:
    """Fit sixteen local responses independently with the release patch order and cosine schedule."""

    torch.manual_seed(settings.contour_seed)
    rng = np.random.default_rng(settings.crop_seed)
    samples = observations(data, cache)
    model = Contours().to(DEVICE).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.contour_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.contour_steps)
    log = []
    for step in range(settings.contour_steps):
        batch = []
        side = int(rng.integers(13, 21)) * 2
        for idx in rng.integers(len(samples), size=4):
            pair = samples[idx]
            y, x = [rng.integers(s - side + 1) for s in (pair.size(-2), pair.size(-1))]
            crop = pair[:, :, y : y + side, x : x + side]
            batch.append(crop.flip(3) if rng.integers(2) else crop)
        frames = channels_last(torch.cat(batch).to(DEVICE))
        source, target = frames[:, :3], frames[:, 3:]
        candidates = model(source)
        with torch.no_grad():
            costs = contour_costs(candidates.detach(), target, (2, 2))
            labels = F.one_hot(costs.argmin(1), 16).permute(0, 3, 1, 2).float()
            weights = blend_mask(labels, (side, side))
        prediction = (candidates * weights[:, :, None]).sum(1)
        loss = contour_distance(prediction, target)[:, :, 4:-4, 4:-4].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.4, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        baseline = contour_distance(source, target)[:, :, 4:-4, 4:-4].mean()
        log.append({"step": step, "loss": loss.item(), "gain": baseline.item() - loss.item()})
    write_rows(output / "contours.csv", log)
    with staged(output / "models/contours.pt") as path:
        torch.save(model.state_dict(), path)
