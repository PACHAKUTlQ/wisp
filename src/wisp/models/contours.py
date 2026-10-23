from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.coding.color import restore, signal
from wisp.device import DEVICE
from wisp.image import blur_tensor, channels_last, gradient, luminance, magnitude, pool_to
from wisp.types import Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def texture_energy(x: Tensor, k: int = 5) -> Tensor:
    """Compute the regularized local root mean square of a detail plane."""

    return (blur_tensor(x * x, k) + 5e-05).sqrt()


def basis(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Extract brightness, two detail scales and the two spatial derivatives."""

    y = luminance(x)
    hi = y - blur_tensor(y)
    lo = y - blur_tensor(y, 7)
    gy, gx = torch.gradient(blur_tensor(y), dim=(2, 3))

    return (y, hi, lo, gx, gy)


class Contours(nn.Module):
    """Learned bank of sixteen local color, contrast and contour displacements."""

    def __init__(self) -> None:
        """Register the dilated feature extractor and zero-initialized response head."""

        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(32, 28, 3, padding=2, dilation=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(28, 28, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(28, 16 * 3, 1),
        )
        nn.init.zeros_(cast(Tensor, self.layers[-1].weight))
        nn.init.zeros_(cast(Tensor, self.layers[-1].bias))

    def forward(self, x: Tensor) -> Tensor:
        """Combine analytic shifts with bounded learned residuals for every candidate."""

        _y, hi, lo, gx, gy = basis(x)
        inp = torch.cat(
            [
                x - 0.5,
                8 * (x - blur_tensor(x)),
                6 * (x - blur_tensor(x, 7)),
                gx * 10,
                gy * 10,
                texture_energy(gx) * 9,
                texture_energy(gy) * 9,
                texture_energy(hi) * 12,
                texture_energy(lo) * 8,
                hi.abs() * 9,
            ],
            1,
        )
        adjust = (
            self.layers(channels_last(inp))
            .reshape(x.size(0), 16, 3, *(x.size(-2), x.size(-1)))
            .tanh()
        )
        a = torch.arange(16, dtype=x.dtype, device=x.device)[None, :, None, None, None]
        angle = a * math.pi / 4
        tilt = angle.cos() * gx[:, None] + angle.sin() * gy[:, None]
        gain = x.new_tensor(
            [0.015] * 8 + [-0.39, -0.15, 0.08, 0.31, -0.23, -0.23, -0.23, -0.23]
        ).view(1, -1, 1, 1, 1)
        d = tilt * torch.where(a < 8, 0.55, torch.where(a < 12, 0.0, 0.38))
        d = d + gain * (0.55 * hi + 0.45 * lo)[:, None]

        return x[:, None] + (d + 0.105 * adjust).clamp(-0.16, 0.16)


def contour_distance(x: Tensor, t: Tensor) -> Tensor:
    """Measure local intensity, edge position and texture amplitude disagreement."""

    def norm(u: Tensor) -> Tensor:
        """Smooth the absolute value around zero for stable optimization."""

        return (u.square() + 5e-05).sqrt()

    def peak(u: Tensor) -> Tensor:
        """Find the strongest nearby response with a three-pixel pooling window."""

        return F.max_pool2d(u, 3, 1, 1)

    g = gradient(x)
    h = gradient(t)
    y, a, b, _, _ = basis(x)
    v, c, d, _, _ = basis(t)
    true = norm(y - v) + 0.4 * norm(a - c) + 0.44 * norm(b - d) + 0.42 * norm(x - t).mean(1, True)
    mismatch = magnitude(g - h)
    over = (magnitude(g) - peak(magnitude(h))).relu()
    miss = (magnitude(h) - peak(magnitude(g))).relu()
    band = norm(texture_energy(a) - texture_energy(c)) + 0.44 * norm(
        texture_energy(b) - texture_energy(d)
    )

    return true + 1.37 * mismatch + 1.22 * band + 3.75 * over + 2.55 * miss


def contour_costs(v: Tensor, t: Tensor, grid: Shape) -> Tensor:
    """Average per-response distortion in each spatial selection cell."""

    b, n, _, h, w = v.shape
    err = contour_distance(v.flatten(0, 1), t.repeat_interleave(n, 0)).reshape(b, n, h, w)

    return pool_to(err, grid)


def blend_mask(sel: Tensor, sz: Shape) -> Tensor:
    """Interpolate the selected labels and normalize sharpened response weights."""

    m = F.interpolate(sel, sz, mode="bilinear", align_corners=False)

    return m**1.67 / (m**1.67).sum(1, True).clamp(min=0.01)


def contour_shape(hw: Shape, avail: int, share: float) -> Shape:
    """Fit a correction grid to the remaining byte allowance and image aspect ratio."""

    h, w = hw
    count = max(4, min(2 * int(share * avail), round(h * w / 130)))
    choices = [(y, x) for y in range(2, 30) for x in range(2, 30) if y * x <= count]

    return min(
        choices,
        key=lambda ij: (
            abs(math.log(ij[0] * w / (ij[1] * h))) ** 1.45 + 0.78 * (1 - ij[0] * ij[1] / count)
        ),
    )


def pack_labels(x: Tensor) -> bytes:
    """Serialize four-bit labels in row order and zero-pad the last low nibble."""

    a = x.detach().cpu().flatten()

    return bytes((F.pad(a, (0, len(a) % 2)).view(-1, 2) @ torch.tensor([16, 1])).tolist())


def unpack_labels(buf: bytes, grid: Shape) -> Tensor:
    """Extract the indicated cell count and remove any trailing padding nibble."""

    return torch.tensor([a >> s & 15 for a in buf for s in (4, 0)], device=DEVICE)[
        : math.prod(grid)
    ].reshape(1, *grid)


def sharpen(x: Tensor) -> Tensor:
    """Add bounded high-frequency contrast where gradients are locally consistent."""

    y = luminance(x)
    g = gradient(x)
    rel = (magnitude(blur_tensor(g, 5)) / (blur_tensor(magnitude(g), 5) + 0.009)).clamp(0, 1)
    detail = 0.74 * (y - blur_tensor(y)) + 0.26 * (y - blur_tensor(y, 5))

    return ((0.085 + 0.14 * rel) * detail).clamp(-0.041, 0.041)


def propose_contours(models: Models, raw: Tensor) -> Tensor:
    """Separate phase correction from contrast before generating sixteen alternatives."""

    v = models.terrain(raw)
    vec = v - v.mean(1, True)
    y = luminance(raw)
    base = y - blur_tensor(y)
    corr = luminance(vec[0])
    hi = 0.58 * base + 0.42 * (y - blur_tensor(y, 7))
    slope = pool_to(hi * corr, (9, 11)) / (pool_to(hi.square(), (9, 11)) + 0.00015)
    phase = corr - hi * F.interpolate(
        slope, (y.size(-2), y.size(-1)), mode="bilinear", align_corners=False
    )
    response = raw.new_tensor(
        [
            -0.27,
            0.005,
            0.15,
            -0.14,
            0.1,
            -0.2,
            0.16,
            -0.08,
            -0.37,
            -0.15,
            0.03,
            0.18,
            -0.21,
            0.13,
            -0.04,
            0.0,
        ]
    )[:, None, None, None]

    return (raw + 0.43 * phase + 0.24 * (vec[0] - corr) + response * hi)[None]


def reconstruct(raw: Tensor, v: Tensor, lab: Tensor) -> Tensor:
    """Blend selected responses and apply the shared final sharpening step."""

    mask = blend_mask(F.one_hot(lab, 16).permute(0, 3, 1, 2).float(), (raw.size(-2), raw.size(-1)))
    z = (v * mask[:, :, None]).sum(1)

    return (z + 0.22 * sharpen(z)).clamp(0, 1)


def select_contours(models: Models, ref: Tensor, p: Tensor, grid: Shape) -> tuple[bytes, Tensor]:
    """Match direction and contrast to the photo before packing the selected labels."""

    curve = signal(ref, p)
    raw = restore(p, curve, 0.9)
    v = propose_contours(models, raw)
    out = v[0] + 0.22 * sharpen(v[0])

    def hi(y: Tensor) -> Tensor:
        """Remove the five-pixel mean from the luminance plane."""

        return luminance(y) - blur_tensor(luminance(y), 5)

    def rms(a: Tensor) -> Tensor:
        """Estimate local root mean square contrast after removing the low frequencies."""

        return (pool_to(a * a, grid) + 0.0001).sqrt()

    def norm(a: Tensor) -> Tensor:
        """Smooth the absolute value around zero for stable optimization."""

        return (a.square() + 4e-05).sqrt()

    cs = 3.5 * norm(rms(hi(out)) - rms(hi(ref))) + 4.2 * norm(
        rms(magnitude(gradient(out))) - rms(magnitude(gradient(ref)))
    )
    g = gradient(out)
    t = gradient(ref)

    def bins(v: Tensor) -> Tensor:
        """Project gradients onto eight evenly spaced orientation axes."""

        axis = torch.arange(8, device=v.device) * math.pi / 4

        return torch.einsum("bchw,co->bohw", v, torch.stack([axis.sin(), axis.cos()]))

    def ghosts(g: Tensor, t: Tensor) -> Tensor:
        """Detect directional responses unsupported by neighboring target gradients."""

        a, b = (bins(g), bins(t))

        return ((a - 0.038).relu() - (F.max_pool2d(b, 3, 1, 1) - 0.038).relu()).relu().amax(1, True)

    edge = pool_to(6 * ghosts(g, t) + 4.2 * ghosts(t, g), grid)
    costs = contour_costs(out[None], ref, grid) + (0.87 * cs + edge)[:, 0][None]
    lab = costs.argmin(1)

    return (curve + pack_labels(lab), reconstruct(raw, v, lab))


def calibrated(models: Models, p: Tensor, cal: bytes, grid: Shape) -> Tensor:
    """Replay global and four-bit contour corrections without the source image."""

    raw = restore(p, cal[:4], 0.9)

    return reconstruct(raw, propose_contours(models, raw), unpack_labels(cal[4:], grid))
