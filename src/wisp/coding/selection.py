from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from wisp.coding.analysis import importance_map
from wisp.coding.people import iter_people, person_fields
from wisp.image import as_array, importance, interpolate, pool_to, resize, tensor
from wisp.models.calibration import calibration_cost
from wisp.models.contours import contour_distance
from wisp.types import FloatArray, Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def extent(s: int, x: float, n: int) -> Shape:
    """Center a one-dimensional crop and shift it inside the image boundaries."""

    left = max(0, min(s - n, round(x - n / 2)))

    return (left, min(s, left + n))


def person_score(
    models: Models, ref: Tensor, ims: Sequence[Image.Image], people: bytes
) -> FloatArray:
    """Compare normalized person crops, balancing mean and worst-case feature errors."""

    h, w = (ref.size(-2), ref.size(-1))
    patches = []
    for a, b, c, d, z in iter_people(people):
        size = min(h, w, max(20, round(1.4 * z), round(2.6 * math.hypot(a - c, b - d))))
        x, X = extent(w, (a + c) * 0.5, size)
        y0, Y = extent(h, 0.42 * b + 0.58 * d, size)
        patches.append((x, y0, X, Y))
    if not patches:
        return np.zeros(len(ims))
    allimgs = torch.cat([ref] + [tensor(i) for i in ims])
    z = torch.cat([interpolate(allimgs[:, :, y:Y, x:X], (80, 80)) for x, y, X, Y in patches])
    z = (z - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / 0.226
    distances = ref.new_zeros(())
    for i, op in enumerate(models.judge.features):
        z = op(z)
        if i in (1, 4, 7, 11):
            f = F.normalize(z, dim=1).view(len(patches), len(allimgs), *z.shape[1:])
            distances = distances + (f[:, 1:] - f[:, :1]).square().sum(2).mean((2, 3))

    return as_array(0.75 * distances.mean(0) + 0.25 * distances.max(0).values)


def deviation(
    models: Models, src: Image.Image, ims: Sequence[Image.Image], people: bytes
) -> FloatArray:
    """Rank rendered candidates by global, local, person and perceptual distortion."""

    ref = tensor(src)
    batch = torch.cat([tensor(i) for i in ims])
    fg = person_fields((ref.size(-2), ref.size(-1)), people)
    cost = calibration_cost(batch, ref)
    wt = importance(ref) ** 0.75 * (1 + fg[:, 1:] * 1.55 + fg[:, :1] * 1.25)
    v = cost * wt
    global_score = as_array(v.mean((1, 2, 3))) / float(wt.mean())
    tiles = pool_to(v, (9, 9)).flatten(1)
    tail = as_array(tiles.topk(7).values.mean(1))
    detail = person_score(models, ref, ims, people)
    percept = models.judge([np.array(src)] + [np.array(i) for i in ims])

    return global_score * 155 + tail * 13 + detail * 4.2 + percept * 13


def combine_costs(visual: FloatArray, n: int, person: tuple[float, float]) -> FloatArray:
    """Add the pose discrepancy only when the source has trusted detections."""

    if n == 0:
        return np.asarray(visual, dtype=np.float64)

    return np.asarray(visual, dtype=np.float64) + 125 * np.asarray(person, dtype=np.float64)


@torch.no_grad()
def portfolio_costs(
    models: Models, src: Image.Image, old: Image.Image, new: Image.Image, geo: bytes
) -> FloatArray:
    """Combine multiple viewing scales and worst-region errors for compatibility selection."""

    ref = tensor(src)
    ims = [old, new]
    stack = [np.array(i) for i in (src, old, new)]

    def vision(n: int) -> FloatArray:
        """Compare source and candidate images at a common long-edge resolution."""

        a = [np.array(resize(i, n)) for i in (src, old, new)]

        return models.judge(a)

    v = models.judge(stack)
    g = torch.cat([tensor(i) for i in ims])
    wt = importance_map(ref, person_fields((ref.size(-2), ref.size(-1)), geo))
    e = contour_distance(g, ref) * wt
    b = pool_to(e, (8, 10)).flatten(1)
    rm = e.mean((1, 2, 3)) + 0.15 * b.topk(8).values.mean(1)

    return (
        55 * v
        + 32 * vision(240)
        + 17 * vision(160)
        + 11 * person_score(models, ref, ims, geo)
        + 95 * as_array(rm)
    )
