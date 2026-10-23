from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
from torch import Tensor
from torch.nn import functional as F

from wisp.image import (
    blur_tensor,
    importance,
    interpolate,
    luma_array,
    luminance,
    norm_rgb,
    resize,
    rgb,
    tensor,
)
from wisp.models.adapters import Adapters
from wisp.models.refinement import Prior
from wisp.types import Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def baseline_grid(size: Shape, capacity: int, ratio: float = 0.855) -> Shape:
    """Choose the compatibility grid in width-first order from the available bytes."""

    width, height = size
    target = (capacity - 6) * ratio

    return min(
        (
            (a, b)
            for a in range(5, 60)
            for b in range(5, 60)
            if 0.91 * target <= a * b <= 1.09 * target
        ),
        key=lambda z: (
            (z[0] * z[1] / target - 1) ** 2 + 1.8 * math.log(z[0] * height / (z[1] * width)) ** 2
        ),
    )


@torch.no_grad()
def uniform_features(
    models: Models, frame: Image.Image, grid: Shape, resolution: int = 320
) -> Tensor:
    """Extract sharpened features on the uniform grid used by the release caches."""

    resized = resize(frame, resolution).resize(
        (16 * grid[0], 16 * grid[1]), Image.Resampling.LANCZOS
    )
    pixels = np.array(resized, "f")
    brightness = luma_array(pixels)
    sharpened = rgb(
        pixels + np.clip(0.17 * (brightness - gf(brightness, 1.06)), -14, 14)[..., None]
    )

    return models.backbone.y_embedder.encoder(tensor(sharpened))[0].permute(1, 2, 0).contiguous()


def structure(x: Tensor, src: Tensor) -> Tensor:
    """Combine luma, chroma and directional errors for the uniform encoding pass."""

    e = norm_rgb(x - src)
    y = luminance(src)
    z = luminance(x)
    dy, dx = torch.gradient(blur_tensor(y), dim=(2, 3))
    fy, fx = torch.gradient(blur_tensor(z), dim=(2, 3))
    orientation = (dy - fy) ** 2 + (dx - fx) ** 2
    val = (e**2 + 0.65 * blur_tensor(e, 5) ** 2).sum(1, keepdim=True)

    return (
        (val + 0.95 * (e[:, :1] - blur_tensor(e[:, :1])) ** 2 + 2 * orientation) * importance(src)
    ).mean()


@torch.enable_grad()
def guidance(models: Models, features: Tensor, src: Tensor) -> Tensor:
    """Project the local reconstruction gradient onto the nearest six codebook choices."""

    backbone = models.backbone
    table = backbone.y_embedder.bottleneck.embedding.weight
    _vals, ids = models.distances(features).topk(6, largest=False)
    choices = table[ids]
    embeddings = choices[:, :, 0].detach().requires_grad_(True)
    base = Adapters(models).to(features.device).requires_grad_(False)
    view = base.synth(embeddings, (src.size(-2), src.size(-1)), 8, 1)
    obj = structure(view, src)
    (derivative,) = torch.autograd.grad(obj, embeddings)
    alignment = (derivative[:, :, None, :] * (choices[:, :, :1] - choices)).sum(-1)

    return alignment / (alignment.square().mean().sqrt() + 1e-10)


def guide_loss(models: Models, x: Tensor, src: Tensor, hw: Shape) -> Tensor:
    """Measure the actual decoded patch error at uniform grid resolution."""

    e = norm_rgb(x - src)
    z = luminance(x)
    y = luminance(src)

    def reduce(v: Tensor) -> Tensor:
        """Average local errors at the resolution of the candidate code grid."""

        return F.adaptive_avg_pool2d(v, hw)

    def power(v: Tensor) -> Tensor:
        """Sum squared errors across channels while retaining the spatial dimensions."""

        return v.square().sum(1, keepdim=True)

    def density(a: Tensor) -> Tensor:
        """Estimate the local residual contrast in a seven-pixel window."""

        return (blur_tensor((a - blur_tensor(a)) ** 2, 5) + 0.0001).sqrt()

    def orientation(a: Tensor) -> Tensor:
        """Return vertical and horizontal gradients of smoothed luminance."""

        return torch.cat(torch.gradient(blur_tensor(a), dim=(2, 3)), dim=1)

    dy = orientation(y)
    dz = orientation(z)
    fidelity = (
        power(e)
        + 0.45 * power(blur_tensor(e, 5))
        + 0.45 * power(e[:, :1] - blur_tensor(e[:, :1]))
        + 2.1 * power(dy - dz)
        + 1.3 * (density(y) - density(z)) ** 2
    )
    under = F.relu(dy.norm(dim=1, keepdim=True) - dz.norm(dim=1, keepdim=True)) ** 2
    ghost = F.relu(dz.norm(dim=1, keepdim=True) - dy.norm(dim=1, keepdim=True)) ** 2
    err = reduce(blur_tensor((fidelity + 1.4 * under + 1.1 * ghost) * importance(src), 7))
    v = (torch.cat([src, x]) - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / 0.226
    for j, op in enumerate(models.judge.features):
        v = op(v)
        if j in (1, 4, 7):
            f = F.normalize(v, dim=1)
            err = err + (0.028 if j == 1 else 0.012) * interpolate(power(f[:1] - f[1:]), hw)
        if j == 7:
            break

    return err[0, 0]


def joint_select(
    models: Models, q: Prior, x: Tensor, ref: Tensor, g: Tensor, boost: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Combine the prior metric and gradient to propose a second uniform code grid."""

    base = models.backbone.y_embedder.bottleneck.embedding.weight
    score, ids = q.decisions(x, base, ref)
    prior = models.distances(x).gather(-1, ids)
    shift = score + prior / 6.0
    shift = (shift - shift[:, :, :1]).clamp(-0.46, 0.46)
    adjust = boost * (0.54 + 0.17 * q.scale.tanh()) * g.clamp(-4.0, 4.0)
    rank = -prior / 6.0 + shift + adjust
    prop = ids.gather(-1, rank.argmax(-1, keepdim=True))[:, :, 0]
    root = ids[:, :, 0]

    return (root, prop)


@torch.no_grad()
def decisions(
    models: Models, q: Prior, x: Tensor, ref: Tensor, g: Tensor, boost: float = 1.15
) -> tuple[Tensor, dict[str, int]]:
    """Compare both decoded alternatives and retain locally beneficial substitutions."""

    root, prop = joint_select(models, q, x, ref, g, boost)
    err = []
    for code in (root, prop):
        view = q.receive(code, (ref.size(-2), ref.size(-1)), 8)
        err.append(guide_loss(models, view, ref, (root.size(0), root.size(1))))
    gain = err[0] - err[1]
    local_gain = gain + 0.32 * blur_tensor(gain[None, None])[0, 0]
    take = local_gain > 5e-05 + 0.035 * err[0]
    idx = torch.where(take, prop, root)

    return (idx, {"proposals": int((prop != root).sum()), "accepted": int((root != idx).sum())})
