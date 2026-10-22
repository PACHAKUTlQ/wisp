from __future__ import annotations

import math
import struct
from itertools import pairwise

import numpy as np
import torch
from scipy.ndimage import gaussian_filter as gf
from scipy.ndimage import maximum_filter
from torch import Tensor

from wisp.image import blur_tensor, luminance, rgb, tensor, to_image
from wisp.types import FloatArray, Shape

Y = np.array([0.299, 0.587, 0.114], np.float32)
RADS = (0.85, 1.45, 2.4, 3.8)


def color(x: FloatArray) -> FloatArray:
    """Transform RGB into luminance and scaled red and blue differences for color anchors."""

    a = x @ Y

    return np.stack([a, 0.72 * (x[..., 0] - a), 0.65 * (x[..., 2] - a)], -1)


def inv(v: FloatArray) -> FloatArray:
    """Recover RGB from the anchor representation without clipping intermediate values."""

    a = v[..., 0]
    r = v[..., 1] / 0.72
    b = v[..., 2] / 0.65

    return np.stack([a + r, a - (0.299 * r + 0.114 * b) / 0.587, a + b], -1)


def blur(x: FloatArray, s: float) -> FloatArray:
    """Apply a spatial Gaussian filter independently to each color channel."""

    return gf(x, (s, s, 0), mode="reflect")


def local(a: FloatArray, x: int, y: int, r: float) -> tuple[FloatArray, FloatArray]:
    """Return a clipped neighborhood view and Gaussian weights centered on one observation."""

    d = int(3 * r)
    x0, y0 = (max(x - d, 0), max(y - d, 0))
    box = a[y0 : y + d + 1, x0 : x + d + 1]
    u, v = np.indices(box.shape[:2], dtype="f")
    z = np.exp(-0.5 * ((u + y0 - y) ** 2 + (v + x0 - x) ** 2) / (r * r))

    return (box, z)


def apply_mark(rec: FloatArray, word: bytes) -> None:
    """Apply one four-byte anchor to the working color representation in place."""

    x, y, q = struct.unpack(">BBH", word)
    sig = RADS[q >> 14]
    a = (q >> 10 & 15) * 17
    u = (q >> 5 & 31) * 7 - 112
    v = (q & 31) * 7 - 112
    block, g = local(rec, x, y, sig)
    estimate = (block * (g**3)[..., None]).sum((0, 1)) / (g**3).sum()
    block += g[..., None] * np.clip(
        (np.array((a, u, v)) - estimate) * [0.95, 1.35, 1.35], -140, 140
    )


def priority(src: FloatArray) -> FloatArray:
    """Give extra weight to color that differs strongly from its surroundings."""

    dist = np.linalg.norm(src[..., 1:] - blur(src, 4.0)[..., 1:], axis=2)
    w = 1 + 0.95 * np.clip(gf(dist, 1.35) / 25, 0, 1)

    return w


def pyramid(v: Tensor) -> Tensor:
    """Decompose a tensor into four differences between successive blur levels."""

    levels = [v]
    for k in (3, 7, 17):
        levels.append(blur_tensor(v, k))
    levels.append(v.mean((2, 3), keepdim=True))

    return torch.stack([a - b for a, b in pairwise(levels)])


def powers(x: Tensor) -> Tensor:
    """Measure four luminance band strengths and the global chroma variation."""

    d = pyramid(luminance(x))
    p = d.square().mean((1, 2, 3, 4)).sqrt()
    y = luminance(x)
    c = x - y
    cc = c - c.mean((2, 3), keepdim=True)
    chroma = cc.square().mean().sqrt()

    return torch.cat([p, chroma[None]])


def signal(ref: Tensor, x: Tensor) -> bytes:
    """Quantize the five scale corrections and three offsets into four bytes."""

    ratio = (powers(ref) + 0.002) / (powers(x) + 0.002)
    offset = (ref - x).mean((0, 2, 3)) * 255
    z = (ratio - 1) / torch.tensor([0.0625, 0.05, 0.042, 0.025, 0.038])
    quant = (torch.cat([z, offset]) + 6).round().clamp(0, 15).byte()

    return bytes((quant[::2] * 16 + quant[1::2]).tolist())


def restore(x: Tensor, data: bytes, amp: float = 1.0) -> Tensor:
    """Reconstruct chroma, brightness and band gains from the four global bytes."""

    a = torch.tensor([j for i in data for j in (i // 16, i % 16)]).float() - 6
    y = luminance(x)
    col = x - y
    bits = a[:4] * torch.tensor([0.069, 0.036, 0.034, 0.028])
    delta = (bits.view(4, 1, 1, 1, 1) * pyramid(y)).sum(0)

    return (
        x
        + a[5:].view(1, 3, 1, 1) / 255.0
        + amp * (delta.clamp(-0.16, 0.16) + a[4] * 0.038 * (col - col.mean((2, 3), keepdim=True)))
    ).clamp(0, 1)


def calibration_shape(hw: Shape) -> Shape:
    """Determine the implicit row and column counts for two-bit corrections."""

    return (max(1, round(hw[0] / 24)), max(1, round(hw[1] / 24)))


def overhead(hw: Shape) -> int:
    """Count global and spatial calibration bytes including final bit padding."""

    return 4 + (math.prod(calibration_shape(hw)) + 3) // 4


def color_anchors(reference: Tensor, prediction: Tensor, limit: int) -> bytes:
    """Select non-overlapping color observations by measured local disagreement."""

    source = color(np.array(to_image(reference), "f"))
    reconstruction = color(np.array(to_image(prediction), "f"))
    weights = priority(source)
    options = []
    saturation = np.linalg.norm(source[:, :, 1:], axis=2)
    for j, r in enumerate(RADS):
        target = blur(source, r * 0.68)
        estimate = blur(reconstruction, r * 0.68)
        chroma = np.linalg.norm(target[:, :, 1:], axis=2)
        residual = np.linalg.norm(target[:, :, 1:] - estimate[:, :, 1:], axis=2)
        rare = weights * (0.4 + np.minimum(chroma / 23, 2.7))
        score = rare * residual * r**0.63
        candidates = (score >= maximum_filter(score, 3)) & (score > 29.0)
        for y0, x0 in zip(*np.where(candidates), strict=True):
            options.append((float(score[y0, x0]), int(x0), int(y0), j))
    out = []
    points = []
    for _, x0, y0, j in sorted(options, reverse=True):
        if len(out) >= limit:
            break
        r = RADS[j]
        if any(((x0 - u) ** 2 + (y0 - v) ** 2 < (1.25 * (r + a)) ** 2 for u, v, a in points)):
            continue
        target, g = local(source, x0, y0, r)
        buf, _ = local(reconstruction, x0, y0, r)
        ss, _ = local(saturation, x0, y0, r)
        gain = (1 + np.minimum(ss / 30, 2.2) ** 2)[..., None]
        rgb0 = np.sum(buf * (g**3)[..., None], (0, 1)) / np.sum(g**3)
        d = ((target - buf) * g[..., None] * gain).sum((0, 1)) / ((g**2)[..., None] * gain).sum(
            (0, 1)
        )
        word = rgb0 + np.array([0.74, 0.83, 0.83]) * d
        a, u, v = np.clip(np.rint(word / [17, 7, 7] + [0, 16, 16]), 0, [15, 31, 31]).astype(int)
        data = struct.pack(">BBH", x0, y0, j * 16384 + a * 1024 + u * 32 + v)
        trial = reconstruction.copy()
        apply_mark(trial, data)
        change, _ = local(trial, x0, y0, r)
        before = np.sum(gain * (buf - target) ** 2)
        after = np.sum(gain * (change - target) ** 2)
        if before - after > 510 and after < before * 0.992:
            out.append(data)
            reconstruction = trial
            points.append((x0, y0, r))

    return b"".join(out)


def apply_anchors(x: Tensor, marks: bytes) -> Tensor:
    """Replay the transmitted color measurements in order on a rendered frame."""

    if not marks:
        return x
    v = color(np.array(to_image(x), "f"))
    for i in range(0, len(marks), 4):
        if marks[i] >= v.shape[1] or marks[i + 1] >= v.shape[0]:
            raise ValueError("mark")
        apply_mark(v, marks[i : i + 4])

    return tensor(rgb(inv(v)))
