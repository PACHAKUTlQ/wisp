from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.coding.color import calibration_shape, restore, signal
from wisp.image import blur_tensor, channels_last, luminance, pool_to
from wisp.types import Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


class Corrector(nn.Module):
    """Two-bit spatial correction network used by sparse and compatible packets."""

    def __init__(self) -> None:
        """Construct the four local response branches in checkpoint order."""

        super().__init__()
        self.v = nn.Sequential(
            nn.Conv2d(14, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 1),
        )
        nn.init.zeros_(cast(Tensor, self.v[-1].weight))
        nn.init.zeros_(cast(Tensor, self.v[-1].bias))

    def forward(self, x: Tensor) -> Tensor:
        """Predict four bounded color and detail responses for each pixel."""

        y = luminance(x)
        hi = y - blur_tensor(y)
        band = y - blur_tensor(y, 7)
        f = torch.cat(
            [
                x - 0.5,
                (x - blur_tensor(x)) * 9,
                (x - blur_tensor(x, 7)) * 5,
                hi.abs() * 7,
                band.abs() * 6,
                blur_tensor(hi.abs(), 7) * 14,
                blur_tensor(band.abs(), 7) * 9,
                blur_tensor(y, 5),
            ],
            1,
        )
        t = self.v(channels_last(f)).reshape(x.shape[0], 4, 4, *(x.size(-2), x.size(-1)))
        boost = x.new_tensor([-0.46, -0.19, 0.015, 0.23]).view(1, 4, 1, 1, 1)
        detail = (
            (0.55 * hi + 0.45 * band)[:, None] * (boost + 0.28 * torch.tanh(t[:, :, 3:4]))
        ).clamp(-0.115, 0.115)

        return x[:, None] + detail + 0.062 * torch.tanh(t[:, :, :3])


def calibration_cost(v: Tensor, t: Tensor) -> Tensor:
    """Penalize color, local contrast and unsupported or missing contours."""

    def norm(x: Tensor) -> Tensor:
        """Smooth the absolute value around zero for stable optimization."""

        return (x.square() + 5e-05).sqrt()

    def ori(x: Tensor) -> Tensor:
        """Return the two components of the smoothed luminance gradient."""

        return torch.cat(torch.gradient(blur_tensor(luminance(x)), dim=(2, 3)), dim=1)

    def rms(x: Tensor, k: int) -> Tensor:
        """Estimate local root mean square contrast after removing the low frequencies."""

        return (
            blur_tensor((luminance(x) - blur_tensor(luminance(x), k)).square(), 7) + 5e-05
        ).sqrt()

    def mag(x: Tensor) -> Tensor:
        """Compute the Euclidean norm across gradient channels."""

        return x.norm(dim=1, keepdim=True)

    a = ori(v)
    b = ori(t)
    ghost = (mag(a) - F.max_pool2d(mag(b), 3, 1, 1) * 1.025).relu()
    miss = (mag(b) - F.max_pool2d(mag(a), 3, 1, 1) * 1.04).relu()
    detail = norm(rms(v, 3) - rms(t, 3)) + 0.49 * norm(rms(v, 7) - rms(t, 7))

    return (
        (norm(v - t) + 0.24 * norm(v - t - blur_tensor(v - t))).mean(1, True)
        + 0.8 * norm(a - b).mean(1, True)
        + 1.58 * detail
        + 2.25 * ghost
        + 0.94 * miss
    )


def gates(x: Tensor, hw: Shape) -> Tensor:
    """Interpolate low-resolution selection weights onto the output pixel grid."""

    return F.interpolate(x, hw, mode="bilinear", align_corners=False)


def select_calibration(outputs: Tensor, t: Tensor, size: Shape) -> tuple[Tensor, Tensor]:
    """Choose the lowest-distortion response in each two-bit cell."""

    b, _, _, h, w = outputs.shape
    per = calibration_cost(outputs.flatten(0, 1), t.repeat_interleave(4, 0)).view(b, 4, h, w)
    local = pool_to(per, size)

    return (local.argmin(1), local)


def predict_calibration(models: Models, p: Tensor, curve: bytes) -> Tensor:
    """Apply the global calibration before predicting local response candidates."""

    return models.corrector(restore(p, curve, 0.9))


def measure_calibration(models: Models, ref: Tensor, p: Tensor) -> bytes:
    """Pack the global curve and four two-bit spatial choices per byte."""

    curve = signal(ref, p)
    lab, _ = select_calibration(
        predict_calibration(models, p, curve), ref, calibration_shape((p.size(-2), p.size(-1)))
    )
    bins = lab.detach().cpu().flatten()

    return curve + bytes(
        (F.pad(bins, (0, -len(bins) % 4)).view(-1, 4) @ torch.tensor([64, 16, 4, 1])).tolist()
    )


def apply_calibration(models: Models, p: Tensor, buf: bytes, strength: float = 0.9) -> Tensor:
    """Decode the spatial choices and interpolate the response weights."""

    shape = calibration_shape((p.size(-2), p.size(-1)))
    lab = torch.tensor([v >> s & 3 for v in buf[4:] for s in (6, 4, 2, 0)], device=p.device)[
        : math.prod(shape)
    ].reshape(1, *shape)
    sel = F.one_hot(lab, 4).permute(0, 3, 1, 2).float()
    m = gates(sel, (p.size(-2), p.size(-1)))[:, :, None]

    return (predict_calibration(models, p, buf[:4]) * m).sum(1).clamp(0, 1)


def adjusted(models: Models, p: Tensor, cal: bytes, pol: int, geo: bytes) -> Tensor:
    """Apply the version-specific correction policy to the decoded preview."""

    if pol == 0:
        return basic_adjust(p, cal, 0.9)
    adj = apply_calibration(models, p, cal)
    raw = restore(p, cal[:4], 0.9)
    if pol == 1:
        return adj
    if pol == 2:
        return adj * 0.55 + raw * 0.45
    delta = adj - raw
    grey = luminance(delta)
    h = luminance(raw) - blur_tensor(luminance(raw))

    return (
        raw + 0.48 * grey + 0.12 * blur_tensor(delta - grey) + 0.065 * h.clamp(-0.12, 0.12)
    ).clamp(0, 1)


LEVELS = (0.62, 0.825, 1.0, 1.17)


def basic_adjust(x: Tensor, buf: bytes, frac: float = 0.86) -> Tensor:
    """Replay the earliest compatible contrast correction on the implicit grid."""

    base = restore(x, buf[:4], frac)
    log = calibration_shape((x.size(-2), x.size(-1)))
    grid = torch.tensor([j >> a & 3 for j in buf[4:] for a in (6, 4, 2, 0)], device=x.device)[
        : math.prod(log)
    ].reshape(1, 1, *log)
    relative = F.interpolate(
        x.new_tensor(LEVELS)[grid], (x.size(-2), x.size(-1)), mode="bilinear", align_corners=False
    )
    y = luminance(base)

    return (
        base
        + ((relative - 1) * (blur_tensor(y, 3) * 0.48 + 0.52 * y - blur_tensor(y, 7))).clamp(
            -0.105, 0.105
        )
    ).clamp(0.0, 1.0)
