from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.device import DEVICE
from wisp.io import digest


def load(p: Path) -> dict[str, Tensor]:
    """Load perceptual weights, including verified legacy checkpoints."""

    if is_zipfile(p):
        return torch.load(p, weights_only=True, map_location="cpu")

    manifest = json.loads((p.parent.parent / "manifest.json").read_text(encoding="utf-8"))

    if p.name != "lps.pth" or manifest.get(f"models/{p.name}") != digest(p):
        raise ValueError(f"Unverified legacy checkpoint: {p}")

    return torch.load(p, weights_only=False, map_location="cpu")


def to_input(im: Image.Image) -> Tensor:
    """Convert a PIL frame to a batched RGB tensor with values in the unit interval."""

    return (
        torch.from_numpy(np.array(im.convert("RGB")))
        .to(DEVICE, dtype=torch.float32)
        .permute(2, 0, 1)[None]
        / 255.0
    )


class Fire(nn.Module):
    """SqueezeNet block with parallel pointwise and spatial expansion paths."""

    def __init__(self, c: int, n: int) -> None:
        """Set the squeeze width and the two expansion branches to match the archive."""

        super().__init__()
        self.squeeze = nn.Conv2d(c, n, 1)
        self.expand1x1 = nn.Conv2d(n, 4 * n, 1)
        self.expand3x3 = nn.Conv2d(n, 4 * n, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Concatenate activated pointwise and spatial responses along the channel axis."""

        v = F.relu(self.squeeze(x))

        return torch.cat([F.relu(self.expand1x1(v)), F.relu(self.expand3x3(v))], 1)


class Distance:
    """Independent LPIPS evaluator using SqueezeNet features and seven linear heads."""

    def __init__(self, root: Path) -> None:
        """Load feature and metric weights separately from the sender networks."""

        def pool() -> nn.MaxPool2d:
            """Create a stride-two pooling layer with the reference rounding behavior."""

            return nn.MaxPool2d(3, 2, ceil_mode=True)

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2),
            nn.ReLU(),
            pool(),
            Fire(64, 16),
            Fire(128, 16),
            pool(),
            Fire(128, 32),
            Fire(256, 32),
            pool(),
            Fire(256, 48),
            Fire(384, 48),
            Fire(384, 64),
            Fire(512, 64),
        )
        self.net.load_state_dict(
            {k[9:]: v for k, v in load(root / "sq.pth").items() if k.startswith("features.")}
        )
        self.net.eval().to(DEVICE).to(memory_format=torch.channels_last)
        self.head = [w.to(DEVICE) for _, w in sorted(load(root / "lps.pth").items())]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
        if len(self.head) != 7:
            raise ValueError("Expected seven LPIPS feature weights.")

    @torch.no_grad()
    def feat(self, im: Image.Image) -> list[Tensor]:
        """Extract unit-length channel vectors at the seven fixed feature layers."""

        x = (to_input(im) - self.mean) / self.std
        fs = []
        for i, m in enumerate(self.net):
            x = m(x)
            if i in (1, 4, 7, 9, 10, 11, 12):
                fs.append(x / (x.square().sum(1, True).sqrt() + 1e-10))

        return fs

    def distance(self, a: Sequence[Tensor], b: Sequence[Tensor]) -> float:
        """Apply the learned channel weights to squared differences at each scale."""

        return float(
            sum(
                (
                    F.conv2d((x - y).square(), w).mean()
                    for x, y, w in zip(a, b, self.head, strict=True)
                )
            )
        )
