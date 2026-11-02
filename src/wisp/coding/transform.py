from __future__ import annotations

from functools import lru_cache
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from scipy.fft import dctn, idctn
from torch import Tensor

from wisp.image import as_array
from wisp.types import FloatArray, Shape

from . import bitplanes
from .bitplanes import Point

_BASIS = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]], dtype=np.float64)
_BASIS /= np.linalg.norm(_BASIS, axis=1, keepdims=True)
_SCALE = 64
_EDGES = (0, 8, 32, 96, 224, 512)

type Indices = NDArray[np.intp]


@lru_cache(maxsize=64)
def _bands(size: Shape) -> tuple[Indices, ...]:
    """Sort DCT bins by physical frequency up to 1/16 cycle per pixel.

    The flattened spectrum is channel first. Integer squared radii and a
    stable sort give both endpoints the same frequency scan.
    """

    h, w = size
    y, x = np.indices(size, dtype=np.int64)
    radius = ((y * w) ** 2 + (x * h) ** 2).ravel()
    low = np.flatnonzero(64 * radius <= (h * w) ** 2)
    scan = low[np.argsort(radius[low], stable=True)]

    return tuple(
        scan[start:end] + channel * h * w
        for channel in range(3)
        for start, end in pairwise(_EDGES)
        if start < len(scan)
    )


def low_energy(error: FloatArray) -> float:
    """Sum squared RGB errors inside the fixed coding band, including DC."""

    h, w = error.shape[:2]
    spectrum = dctn(error, axes=(0, 1), norm="ortho").transpose(2, 0, 1).ravel()

    return float(np.square(spectrum[np.concatenate(_bands((h, w)))]).sum())


def _merge(curve: list[Point], levels: list[Point], limit: int) -> list[Point]:
    """Solve one multiple-choice knapsack stage and discard dominated byte counts."""

    best = {len(p.data): p for p in curve}
    for level in levels:
        for prior in curve:
            cost = len(prior.data) + len(level.data)
            if cost > limit:
                break
            gain = prior.gain + level.gain
            if cost not in best or best[cost].gain < gain:
                best[cost] = Point(prior.data + level.data, gain)

    result: list[Point] = []
    for cost in sorted(best):
        if not result or best[cost].gain > result[-1].gain:
            result.append(best[cost])

    return result


def proposals(reference: Tensor, prediction: Tensor, limit: int) -> list[bytes]:
    """Select the knee and maximum-gain payloads under a byte ceiling.

    Band errors add exactly before clipping. The caller evaluates the
    shortlisted payloads again after all nonlinear display operations.
    """

    if limit < 2:
        return []

    size = reference.size(-2), reference.size(-1)
    error = as_array((reference - prediction)[0].permute(1, 2, 0))
    planes = (error @ _BASIS.T).transpose(2, 0, 1)
    spectrum = dctn(planes, axes=(1, 2), norm="ortho").ravel() * _SCALE
    curve = [Point(b"", 0.0)]
    for band, indices in enumerate(_bands(size)):
        levels = list(bitplanes.prefixes(band, spectrum[indices].tolist(), limit))
        if levels:
            curve = _merge(curve, levels, limit)

    peak = curve[-1]
    if not peak.data:
        return []

    def surplus(point: Point) -> float:
        """Measure vertical distance above the line joining zero to the final point."""

        return point.gain / peak.gain - len(point.data) / len(peak.data)

    knee = max(curve, key=surplus)

    return [knee.data, peak.data] if knee.data else [peak.data]


def apply_transform(image: Tensor, data: bytes) -> Tensor:
    """Add a decoded opponent-color DCT residual on the image's original device."""

    if not data:
        return image

    h, w = image.size(-2), image.size(-1)
    bands = _bands((h, w))
    groups = bitplanes.decode(data, [len(indices) for indices in bands])
    spectrum = np.zeros(3 * h * w, dtype=np.float64)
    for indices, values in zip(bands, groups, strict=True):
        spectrum[indices] = values

    planes = idctn(spectrum.reshape(3, h, w), axes=(1, 2), norm="ortho")
    delta = (_BASIS.T @ planes.reshape(3, -1)).reshape(3, h, w) / _SCALE

    return (image + image.new_tensor(delta)[None]).clamp(0, 1)
