from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch import Tensor
from torch.nn import functional as F

from wisp.coding.people import iter_people
from wisp.device import DEVICE
from wisp.image import as_array, blur_tensor, importance, luminance, norm_rgb
from wisp.types import Shape

STEPS = (
    torch.tensor([40, 61, 91, 133, 185, 255, 360, 540], dtype=torch.float32, device=DEVICE) / 255.0
)

if TYPE_CHECKING:
    from wisp.models.store import Models


def inverse_normalized(v: Tensor) -> Tensor:
    """Convert normalized luma and chroma residuals into additive RGB corrections."""

    y, r, b = (v[:, 0:1], v[:, 1:2] / 0.76, v[:, 2:] / 0.65)

    return torch.cat([y + r, y - (0.299 * r + 0.114 * b) / 0.587, y + b], 1)


def positions(geo: bytes, hw: Shape) -> list[Shape]:
    """Locate the two six-pixel observation windows associated with each person."""

    h, w = hw
    points = []
    for x, y, u, v, _z in iter_people(geo):
        for a, b in [(x, y), ((x + u + 1) // 2, (y + v + 1) // 2)]:
            points.append((max(0, min(w - 6, a - 3)), max(0, min(h - 6, b - 3))))

    return points


def correct_people(
    models: Models,
    image: Tensor,
    geometry: bytes,
    stream: bytes | None = None,
    ref: Tensor | None = None,
) -> tuple[Tensor, Tensor, bytes]:
    """Encode or replay signed residuals at the head and torso of each person."""

    centers = positions(geometry, (image.size(-2), image.size(-1)))
    words = []
    corrected = image.clone()
    coverage = torch.zeros_like(luminance(image))
    if not centers:
        return (corrected, coverage, b"")
    dictionary = models.residuals
    if stream is not None and len(stream) != 2 * len(centers):
        raise ValueError("appearance length")
    for j, (left, top) in enumerate(centers):
        block = corrected[:, :, top : top + 6, left : left + 6]
        if stream is None:
            if ref is None:
                raise ValueError("Missing reference for appearance encoding.")
            residual = norm_rgb(ref[:, :, top : top + 6, left : left + 6] - block).flatten()
            dots = dictionary @ residual
            index = int(dots.abs().argmax())
            gain = int((STEPS - dots[index].abs()).abs().argmin())
            code = index + (int(dots[index] < 0) << 12) + (gain << 13)
            if dots[index].abs() < 0.08:
                code = 0
        else:
            code = int.from_bytes(stream[2 * j : 2 * j + 2], "big")
        words.append(code.to_bytes(2, "big"))
        if code == 0:
            continue
        signal = dictionary[code & 4095].view(1, 3, 6, 6)
        delta = inverse_normalized(signal) * STEPS[code >> 13] * (1 - 2 * (code >> 12 & 1))
        block += delta * 0.91
        coverage[:, :, top : top + 6, left : left + 6] = 1

    return (corrected, coverage, b"".join(words))


def apply_residuals(models: Models, image: Tensor, stream: bytes) -> tuple[Tensor, Tensor]:
    """Add four-byte observations at their explicit coordinates and record coverage."""

    corrected = image.clone()
    coverage = torch.zeros_like(luminance(image))
    h, w = (image.size(-2), image.size(-1))
    for i in range(0, len(stream), 4):
        left, top = stream[i : i + 2]
        code = int.from_bytes(stream[i + 2 : i + 4], "big")
        if left > w - 6 or top > h - 6:
            raise ValueError("coordinates")
        pattern = models.residuals[code & 4095].view(1, 3, 6, 6)
        delta = inverse_normalized(pattern) * STEPS[code >> 13] * (1 - 2 * (code >> 12 & 1))
        corrected[:, :, top : top + 6, left : left + 6] += delta * 0.94
        coverage[:, :, top : top + 6, left : left + 6] = 1

    return (corrected, coverage)


def encode_residuals(
    models: Models, image: Tensor, ref: Tensor, limit: int, people: Tensor
) -> tuple[Tensor, Tensor, bytes]:
    """Rank local errors and select disjoint patches within the remaining word limit."""

    if limit == 0:
        return (image, torch.zeros_like(luminance(image)), b"")
    residual = norm_rgb(ref - image)
    score = residual.square().sum(1, True) + 0.62 * (residual - blur_tensor(residual)).square().sum(
        1, True
    )
    score = F.avg_pool2d(
        score * importance(ref) ** 0.8 * (1 + 1.55 * people[:, 1:] + 0.85 * people[:, :1]),
        6,
        stride=1,
    )[0, 0]
    peaks = as_array(score)
    candidates = np.argwhere(maximum_filter(peaks, 5) == peaks)
    coords = sorted(candidates, key=lambda yx: -peaks[tuple(yx)])[: max(20, limit * 8)]
    a = torch.stack([residual[0, :, v : v + 6, u : u + 6].flatten() for v, u in coords])
    dots = a @ models.residuals.T
    magnitude, indices = dots.abs().max(1)
    scale = (STEPS[None] - magnitude[:, None]).abs().argmin(1)
    code = indices + ((dots.gather(1, indices[:, None])[:, 0] < 0).long() << 12) + (scale << 13)
    gain = (2 * magnitude - 0.94 * STEPS[scale]) * 0.94 * STEPS[scale]
    score = gain.new_tensor([peaks[tuple(j)] for j in coords])
    utility = (gain / (a.square().sum(1) + 0.0001)) ** 1 * score
    positions_taken = []
    chunks = []
    for j in utility.argsort(descending=True).tolist():
        if gain[j] <= 0.001 or len(positions_taken) >= limit:
            break
        b, a = map(int, coords[j])
        if any((abs(b - t) < 6 and abs(a - s) < 6 for t, s in positions_taken)):
            continue
        positions_taken.append((b, a))
        chunks.append(bytes([a, b]) + int(code[j]).to_bytes(2, "big"))
    stream = b"".join(chunks)

    return (*apply_residuals(models, image, stream), stream)


def pad_tiles(x: Tensor) -> Tensor:
    """Extend the bottom and right edges to complete the last six-pixel tiles."""

    h, w = (x.size(-2), x.size(-1))

    return F.pad(x, (0, -w % 6, 0, -h % 6))


def pool(x: Tensor) -> Tensor:
    """Average the padded frame on the legacy six-pixel correction lattice."""

    return F.avg_pool2d(pad_tiles(x), 6, 6)


def action_bank(x: Tensor) -> Tensor:
    """Construct the fixed bank of 64 compatible shifts and tonal corrections."""

    H, W = (x.size(-2), x.size(-1))
    t = F.pad(x, (2, 2, 2, 2), mode="replicate")
    move = torch.cat(
        [t[:, :, i : i + H, j : j + W] - x for i in range(5) for j in range(5) if (i, j) != (2, 2)],
        0,
    )
    l = luminance(x)
    hp = l - blur_tensor(l, 5)
    lut = x.new_tensor([-48, -34, -23, -14, -8, 8, 14, 23, 34, 48]).view(-1, 1, 1, 1) / 255.0
    dc = torch.zeros_like(x) + lut
    contrast = torch.cat([a * hp for a in (-0.9, -0.5, 0.35, 0.75)], 0).expand(-1, 3, -1, -1)
    slopes = torch.cat(
        [luminance(x - blur_tensor(x, 3)) * 0.7, -luminance(x - blur_tensor(x, 3))], 0
    ).expand(-1, 3, -1, -1)
    fade = x.new_tensor([0.65, 0.94, 1.0, 1.0, 0.94, 0.65])
    rows = torch.arange(H, device=x.device) % 6
    columns = torch.arange(W, device=x.device) % 6
    mask = fade[rows, None] * fade[columns][None, :]

    return torch.cat([move, 0.52 * move, dc, contrast, slopes], 0) * mask


def mix_actions(x: Tensor, actions: Tensor, matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Expand tile labels, add their selected corrections and return the coverage mask."""

    weight = matrix.repeat_interleave(6, 1).repeat_interleave(6, 2)[:, : x.shape[2], : x.shape[3]]
    d = (actions * weight[:, None]).sum(0, keepdim=True)

    return (x + d, weight.sum(0)[None, None])


def recover_actions(x: Tensor, words: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Place legacy two-byte actions after validating unique tile addresses."""

    a = action_bank(x)
    q = pool(x).shape[2:]
    mat = x.new_zeros((64, math.prod(q)))
    ids = torch.tensor(words, dtype=torch.long, device=x.device)
    addr = ids // 64
    if len(addr) and (addr.max() >= mat.shape[1] or addr.unique().numel() != len(addr)):
        raise ValueError("tile")
    mat[ids % 64, addr] = 1

    return mix_actions(x, a, mat.view(64, *q))


def fold_tiles(p: Tensor, hw: Shape) -> Tensor:
    """Assemble flattened six-by-six tiles and discard temporary edge padding."""

    size = tuple((i + 5) // 6 * 6 for i in hw)

    return F.fold(p.T[None], size, 6, stride=6)[:, :, : hw[0], : hw[1]]


def place_shapes(models: Models, x: Tensor, words: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Decode signed luminance patches from archived three-byte observations."""

    a = F.unfold(pad_tiles(luminance(x)), 6, stride=6)[0].T.contiguous().zero_()
    t = torch.tensor(words, dtype=torch.long, device=x.device)
    ad = t // 16384
    if len(t):
        if ad.max() >= len(a) or ad.unique().numel() != len(t):
            raise ValueError("shape data")
        a[ad] = models.atoms[t % 1024] * ((1 - 2 * (t // 1024 % 2)) * STEPS[t // 2048 % 8])[:, None]

    return (
        x + fold_tiles(a, (x.size(-2), x.size(-1))),
        fold_tiles((a != 0).float(), (x.size(-2), x.size(-1))),
    )
