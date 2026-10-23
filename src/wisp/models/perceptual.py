from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wisp.types import FloatArray, ImageArray


class Perceptual(nn.Module):
    """Generic AlexNet visual distances for sender-side selection, separate from evaluation networks."""

    def __init__(self, weights: Path) -> None:
        """Load the release feature extractor from the local NumPy weight archive."""

        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, 4, 2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
        )
        with np.load(weights) as f:
            self.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: Sequence[ImageArray]) -> FloatArray:
        """Compare each candidate to the first image using normalized feature distances."""

        x = (
            torch.from_numpy(np.array(images, "f"))
            .to(next(self.parameters()).device)
            .permute(0, 3, 1, 2)
            .contiguous(memory_format=torch.channels_last)
            / 255.0
        )
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        v = x.new_zeros(len(images) - 1)
        for j, m in enumerate(self.features):
            x = m(x)
            if j in (1, 4, 7, 9, 11):
                f = F.normalize(x, dim=1)
                v += (f[1:] - f[:1]).square().sum(1).mean((1, 2))

        return v.detach().cpu().numpy()
