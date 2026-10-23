from __future__ import annotations

from typing import cast

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.device import DEVICE
from wisp.types import FloatArray, Shape


def shape(im: Image.Image, n: int = 192) -> Shape:
    """Compute width and height at a fixed long edge while preserving the aspect ratio."""

    return (
        max(1, round(n * im.size[0] / max(im.size))),
        max(1, round(n * im.size[1] / max(im.size))),
    )


def resize(im: Image.Image, n: int = 192) -> Image.Image:
    """Apply EXIF orientation, convert to RGB and resize using Lanczos filtering."""

    im = ImageOps.exif_transpose(im).convert("RGB")

    return im.resize(shape(im, n), Image.Resampling.LANCZOS)


def rgb(v: FloatArray) -> Image.Image:
    """Round and clamp an array in the byte range before constructing a PIL image."""

    return Image.fromarray(np.clip(np.rint(v), 0, 255).astype("uint8"))


def luma_array(x: FloatArray) -> FloatArray:
    """Project the last RGB axis onto the compatibility luminance coefficients."""

    return x @ np.array([0.299, 0.587, 0.114], np.float32)


def tensor(im: Image.Image) -> Tensor:
    """Convert an RGB image to a single channels-last batch with normalized intensities."""

    return (
        (torch.from_numpy(np.array(im)).to(DEVICE, dtype=torch.float32) / 255)
        .permute(2, 0, 1)[None]
        .contiguous(memory_format=torch.channels_last)
    )


def channels_last(x: Tensor) -> Tensor:
    """Make the physical layout channels-last without changing the logical shape."""

    return x.contiguous(memory_format=torch.channels_last)


def as_array(v: Tensor) -> FloatArray:
    """Detach a CPU view for diagnostics or serialization outside the gradient path."""

    return v.detach().cpu().numpy()


def to_image(v: Tensor) -> Image.Image:
    """Round the first normalized RGB sample to the displayed eight-bit precision."""

    return rgb(as_array(v[0].permute(1, 2, 0)) * 255.0)


def blur_tensor(x: Tensor, k: int = 3) -> Tensor:
    """Average spatial neighborhoods while excluding padding at the frame boundaries."""

    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def luminance(x: Tensor) -> Tensor:
    """Reduce a batch of RGB planes to one luminance channel per sample."""

    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def interpolate(x: Tensor, hw: Shape) -> Tensor:
    """Resample to a height-first shape using antialiased bicubic interpolation."""

    return F.interpolate(x, hw, mode="bicubic", align_corners=False, antialias=True)


def straight_through(z: Tensor, q: Tensor) -> Tensor:
    """Use the quantized value in the forward pass and the soft derivative in training."""

    return q.detach() + z - z.detach()


def round_rgb(x: Tensor) -> Tensor:
    """Clamp and round to display precision with a straight-through derivative."""

    return straight_through(x, (x.clamp(0, 1) * 255).round() / 255)


def dense(c: int, r: int, d: int) -> nn.Sequential:
    """Construct a two-layer scoring head with an initially zero residual."""

    z = nn.Sequential(nn.Linear(c, r), nn.SiLU(), nn.Linear(r, d))
    nn.init.zeros_(cast(Tensor, z[-1].weight))
    nn.init.zeros_(cast(Tensor, z[-1].bias))

    return z


def adapter(d: int, r: int) -> nn.Sequential:
    """Construct a low-rank pointwise residual with a zero output projection."""

    z = nn.Sequential(nn.Conv2d(d, r, 1, bias=False), nn.SiLU(), nn.Conv2d(r, d, 1, bias=False))
    nn.init.zeros_(cast(Tensor, z[-1].weight))

    return z


def assemble_pixels(z: Tensor, h: int, w: int, u: int) -> Tensor:
    """Rearrange per-site subpixels into a contiguous full-frame RGB batch."""

    return z.reshape(h, w, u, u, -1).permute(4, 0, 2, 1, 3).reshape(1, -1, h * u, w * u)


def norm_rgb(x: Tensor) -> Tensor:
    """Express RGB errors as luma and two scaled chromatic differences."""

    l = luminance(x)

    return torch.cat([l, (x[:, :1] - l) * 0.76, (x[:, 2:] - l) * 0.65], 1)


def importance(src: Tensor) -> Tensor:
    """Boost local color contrast relative to the surrounding nine-pixel window."""

    v = norm_rgb(src)
    c = (v[:, 1:] - blur_tensor(v[:, 1:], 9)).norm(dim=1, keepdim=True)

    return 1 + 1.4 * blur_tensor((c / 0.105).clamp(0, 1), 5)


def magnitude(z: Tensor) -> Tensor:
    """Compute a regularized channel norm at each spatial location."""

    return (z.square().sum(1, True) + 1e-07).sqrt()


def gradient(x: Tensor) -> Tensor:
    """Return vertical and horizontal differences of locally averaged luminance."""

    return torch.cat(torch.gradient(blur_tensor(luminance(x)), dim=(2, 3)), 1)


def pool_to(z: Tensor, hw: Shape) -> Tensor:
    """Average the source into the requested height-first grid."""

    return F.adaptive_avg_pool2d(z, hw)


def warp(frame: Tensor, disp: Tensor, hw: Shape) -> Tensor:
    """Sample pixel-center coordinates using a displacement expressed in source pixels."""

    h, w = hw
    yy, xx = torch.meshgrid(
        (torch.arange(h, device=frame.device) + 0.5) * 2 / h - 1,
        (torch.arange(w, device=frame.device) + 0.5) * 2 / w - 1,
        indexing="ij",
    )
    offset = F.interpolate(disp, hw, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    grid = torch.stack([xx, yy], -1) + offset * disp.new_tensor(
        [2 / disp.shape[-1], 2 / disp.shape[-2]]
    )

    return F.grid_sample(
        frame, grid[None], mode="bicubic", align_corners=False, padding_mode="border"
    )
