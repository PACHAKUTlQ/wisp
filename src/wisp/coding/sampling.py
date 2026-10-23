from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.device import DEVICE
from wisp.image import (
    as_array,
    blur_tensor,
    channels_last,
    gradient,
    luminance,
    magnitude,
    pool_to,
    round_rgb,
    warp,
)
from wisp.types import FloatArray, Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def inputs(src: Tensor, p: Tensor, hw: Shape) -> Tensor:
    """Pool source and person features onto the sampling network input grid."""

    z = luminance(src)
    diff = src - z
    dx, dy = torch.gradient(blur_tensor(z), dim=(2, 3))
    r = (diff - blur_tensor(diff, 11)).norm(dim=1, keepdim=True)
    f = torch.cat(
        [
            z,
            abs(z - blur_tensor(z)),
            abs(z - blur_tensor(z, 7)),
            abs(z - blur_tensor(z, 15)),
            r,
            diff.norm(dim=1, keepdim=True),
            abs(dx),
            abs(dy),
            p,
        ],
        1,
    )

    return torch.cat(
        [torch.log1p(pool_to(f, hw) * 30), torch.log1p(F.adaptive_max_pool2d(f, hw) * 9)], 1
    )


class DensityPredictor(nn.Module):
    """Spatial predictor shared by the original sampler and joint initialization."""

    def __init__(self) -> None:
        """Construct the convolutional sampler with the checkpoint channel layout."""

        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(20, 22, 1),
            nn.SiLU(),
            nn.Conv2d(22, 18, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(18, 8, 1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict a relative spatial score before control-point quantization."""

        return self.model(x)


def feature_shape(hw: Shape) -> Shape:
    """Compute the intermediate feature grid used by the density predictor."""

    return (max(2, round(hw[0] / 12)), max(2, round(hw[1] / 12)))


def control_shape(hw: Shape) -> Shape:
    """Compute the two-bit control grid from the displayed image dimensions."""

    return (max(2, round(hw[0] / 27)), max(2, round(hw[1] / 27)))


def density_size(hw: Shape) -> int:
    """Count the packed control bytes, including unused bits of the last byte."""

    return (math.prod(control_shape(hw)) + 3) // 4


def pack_density(labels: Tensor) -> bytes:
    """Serialize four two-bit labels per byte, most significant label first."""

    v = labels.detach().cpu().long().flatten()

    return bytes((F.pad(v, (0, -len(v) % 4)).view(-1, 4) @ torch.tensor([64, 16, 4, 1])).tolist())


def unpack_density(buf: bytes, shape: Shape) -> Tensor:
    """Expand control labels into a single-channel tensor without trailing padding."""

    v = [a >> s & 3 for a in buf for s in (6, 4, 2, 0)]

    return torch.tensor(v[: math.prod(shape)], dtype=torch.float32, device=DEVICE).view(
        1, 1, *shape
    )


@functools.lru_cache(64)
def cosine_basis(n: int) -> Tensor:
    """Cache an orthonormal cosine transform for a single Neumann boundary axis."""

    a = torch.arange(n, dtype=torch.float64, device=DEVICE)
    q = torch.cos(a[:, None] * (a[None] + 0.5) * math.pi / n) * math.sqrt(2 / n)
    q[0] /= math.sqrt(2)

    return q.float()


def transport(density: Tensor) -> tuple[Tensor, Tensor]:
    """Solve the Neumann Poisson equation and trace both differentiable sampling maps."""

    height, width = (density.size(-2), density.size(-1))
    y, x = torch.meshgrid(
        torch.arange(height, device=density.device),
        torch.arange(width, device=density.device),
        indexing="ij",
    )
    eigenvalues = (
        4 * torch.sin(math.pi * y / (2 * height)) ** 2
        + 4 * torch.sin(math.pi * x / (2 * width)) ** 2
    )
    eigenvalues[0, 0] = 1
    vertical_basis, horizontal_basis = (cosine_basis(height), cosine_basis(width))
    rho = density[0, 0]
    potential = (
        vertical_basis.T
        @ (-(vertical_basis @ (rho - 1) @ horizontal_basis.T) / eigenvalues)
        @ horizontal_basis
    )
    dy, dx = torch.gradient(F.pad(potential[None, None], (1, 1, 1, 1), mode="replicate")[0, 0])
    field = torch.stack((dx[1:-1, 1:-1], dy[1:-1, 1:-1], rho), 0)[None]
    base = torch.stack((x + 0.5, y + 0.5), -1)[None]
    scale = density.new_tensor([2 / width, 2 / height])

    def fetch(p: Tensor, t: float) -> Tensor:
        """Interpolate the velocity field at the current integration time and coordinates."""

        sample = F.grid_sample(
            field, p * scale - 1, mode="bilinear", align_corners=False, padding_mode="border"
        )

        return (sample[:, :2] / ((1 - t) * sample[:, 2:] + t)).permute(0, 2, 3, 1)

    def integrate(start: float, dt: float) -> Tensor:
        """Trace the sampling map with six symmetric midpoint steps."""

        positions = base
        for i in range(6):
            t = start + dt * i
            midpoint = positions + fetch(positions, t) * (0.5 * dt)
            positions = positions + fetch(midpoint, t + 0.5 * dt) * dt

        return (positions - base).permute(0, 3, 1, 2)

    return (integrate(0.0, 1 / 6), integrate(1.0, -1 / 6))


def preprocess(models: Models, frame: Tensor, backward: Tensor, size: Shape) -> Tensor:
    """Warp and sharpen the source while retaining derivatives through the frozen encoder."""

    warped = warp(frame, backward, size)
    brightness = luminance(warped)
    warped = round_rgb(
        warped + (0.17 * (brightness - blur_tensor(brightness))).clamp(-0.052, 0.052)
    )

    return (
        models.backbone.y_embedder.encoder(channels_last(warped))[0].permute(1, 2, 0).contiguous()
    )


def context(person: Tensor, density: Tensor, backward: Tensor, shape: Shape) -> Tensor:
    """Map pose, density and local variation into the five conditioning channels."""

    channels = torch.cat(
        [
            person,
            density - 1,
            blur_tensor(person[:, 1:], 7),
            magnitude(gradient(density.expand(-1, 3, -1, -1))),
        ],
        1,
    )

    return pool_to(warp(channels, backward, (person.size(-2), person.size(-1))), shape)


def jacobian(displacement: Tensor) -> FloatArray:
    """Evaluate the determinant of the pixel-coordinate map for deformation diagnostics."""

    coordinates = (
        np.indices((displacement.size(-2), displacement.size(-1))) + as_array(displacement)[0, ::-1]
    )
    a, b = np.gradient(coordinates[0])
    c, d = np.gradient(coordinates[1])

    return a * d - b * c
