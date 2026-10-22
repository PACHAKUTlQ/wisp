from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from wisp.image import as_array, blur_tensor, channels_last, dense, luminance, round_rgb, to_image
from wisp.models.adapters import Adapters

if TYPE_CHECKING:
    from wisp.models.store import Models


class Prior(Adapters):
    """Shared initialization and local confidence model for the transmitted observations."""

    def __init__(self, models: Models) -> None:
        """Restore the original appearance, confidence and residual head topology."""

        super().__init__(models)
        self.obs = dense(7, 20, 1)
        self.risk = nn.Sequential(
            nn.Conv2d(12, 20, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(20, 16, 3, padding=2, dilation=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        self.detail = nn.Sequential(
            nn.Conv2d(7, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 3, padding=1)
        )
        nn.init.zeros_(cast(Tensor, self.detail[-1].weight))
        nn.init.zeros_(cast(Tensor, self.detail[-1].bias))

    def display(
        self, x: Tensor, origin: Tensor, cov: Tensor, amount: float = 0.26
    ) -> tuple[Tensor, Tensor]:
        """Gate local detail changes by the estimated reconstruction reliability."""

        y = luminance(x)
        d = y - blur_tensor(y, 3)
        w = y - blur_tensor(y, 7)
        m = x - origin
        inp = torch.cat(
            [
                x - 0.5,
                (x - blur_tensor(x, 5)).abs() * 9,
                blur_tensor(d.abs(), 5) * 17,
                blur_tensor(w.abs(), 5) * 11,
                m.abs() * 8,
                cov,
            ],
            1,
        )
        logits = self.risk(inp.detach())
        prob = logits.sigmoid()
        gate = 1 - 0.78 * prob
        delta = self.detail(torch.cat([x - 0.5, d * 8, w * 6, cov, prob], 1)).tanh() * 0.026
        out = x + gate * (delta + (amount * d).clamp(-0.062, 0.062))

        return (round_rgb(out), logits)


def features(models: Models, raw: Tensor, base: Tensor, corrected: Tensor, cov: Tensor) -> Tensor:
    """Assemble the calibrated image, measured differences and coverage for refinement."""

    x, logits = models.prior.display(corrected, base, cov, 0.18)
    y = luminance(x)
    body = torch.cat(
        [
            x - 0.5,
            (x - blur_tensor(x)) * 8,
            (x - blur_tensor(x, 7)) * 5,
            (corrected - base) * 9,
            (base - raw) * 11,
            logits.sigmoid(),
            cov,
            blur_tensor((y - blur_tensor(y, 3)).abs(), 5) * 17,
            blur_tensor((y - blur_tensor(y, 7)).abs(), 5) * 10,
        ],
        1,
    )

    return torch.cat([x, body], 1)


class Reliability(nn.Module):
    """Local risk estimator and bounded RGB refinement network."""

    def __init__(self) -> None:
        """Initialize the spatial features and five-channel refinement head."""

        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(19, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(24, 5, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(cast(Tensor, self.head.bias))

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Return an additive image adjustment and a local error logit."""

        x = inputs[:, :3]
        f = inputs[:, 3:]
        v = self.head(self.features(f))
        logit = torch.logit(f[:, 15:16].clamp(0.005, 0.995)) + v[:, 3:4]
        risk = logit.sigmoid()
        delta = 0.088 * torch.tanh(v[:, :3])
        detail = luminance(x) - blur_tensor(luminance(x))
        change = 0.52 * v[:, 4:5].tanh() * detail
        adj = (delta + change) * (1 - 0.42 * risk)

        return (adj, logit)


def blend(
    models: Models, raw: Tensor, base: Tensor, z: Tensor, mask: Tensor, strength: float = 0.8
) -> tuple[Image.Image, Image.Image]:
    """Combine the corrections into one RGB image and a grayscale risk estimate."""

    inp = features(models, raw, base, z, mask)
    delta, logit = models.guard(channels_last(inp))

    return (
        to_image(inp[:, :3] + delta * strength),
        Image.fromarray(np.uint8(as_array(logit.sigmoid()[0, 0]) * 255 + 0.5)),
    )
