from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.types import Shape

SCALE = 128
LIMIT = 16
WEIGHT_SCALE = 1024
SYMBOLS = 256


def checkerboard(shape: Shape, device: torch.device) -> Tensor:
    """Mark even sites in row-major order, including the top-left corner."""

    rows, cols = shape

    return (torch.arange(rows, device=device)[:, None] + torch.arange(cols, device=device)) % 2 == 0


def quantize(x: Tensor, scale: int, limit: float) -> Tensor:
    """Simulate the signed fixed-point lattice while retaining gradients inside its range."""

    bounded = x.clamp(-limit, limit)
    rounded = (bounded * scale + 0.5).floor() / scale

    return bounded + (rounded - bounded).detach()


def features(x: Tensor) -> Tensor:
    """Saturate hidden activations at the same bounds in training and on the wire."""

    if x.is_floating_point():
        return quantize(x, SCALE, LIMIT)

    return x.clamp(-LIMIT * SCALE, LIMIT * SCALE)


class FixedConv(nn.Conv2d):
    """Fit with simulated quantization and code with signed integer dot products."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 1) -> None:
        """Preserve the token lattice with symmetric zero padding."""

        super().__init__(inputs, outputs, kernel, padding=kernel // 2)

    def forward(self, input: Tensor) -> Tensor:
        """Round once per dot product, with the bias in accumulator units."""

        x = input
        bias = cast(Tensor, self.bias)
        kernel = self.kernel_size[0]
        pad = kernel // 2
        if x.is_floating_point():
            weight = quantize(self.weight, WEIGHT_SCALE, 0.5)
            offset = quantize(bias, SCALE * WEIGHT_SCALE, LIMIT)

            return features(F.conv2d(x, weight, offset, padding=pad))

        planes = F.pad(x, (pad, pad, pad, pad)) if pad else x
        windows = planes.unfold(2, kernel, 1).unfold(3, kernel, 1)
        pixels = windows.permute(0, 2, 3, 1, 4, 5).flatten(3)
        # At most 1,600 products of magnitudes 2,048 and 512 fit in a signed int32.
        weights = self.weight.flatten(1).T.numpy()
        values = pixels.reshape(-1, pixels.size(-1)).numpy() @ weights
        outputs = torch.from_numpy(values).view(*pixels.shape[:3], self.out_channels)
        sums = outputs.permute(0, 3, 1, 2) + bias[None, :, None, None]

        return features((sums + WEIGHT_SCALE // 2) // WEIGHT_SCALE)


class Residual(nn.Module):
    """Mix neighboring features through a narrow spatial branch and an identity path."""

    def __init__(self, width: int) -> None:
        """Keep the bottleneck at half the residual width."""

        super().__init__()
        self.spatial = FixedConv(width, width // 2, 3)
        self.project = FixedConv(width // 2, width)

    def forward(self, x: Tensor) -> Tensor:
        """Apply a bounded residual update without any batch-dependent normalization."""

        return features(x + self.project(self.spatial(x).relu())).relu()


class Checkerboard(nn.Module):
    """Predict 256 discrete codebook probabilities in two causally ordered passes."""

    control_mass: Tensor

    def __init__(self, control_mass: Tensor) -> None:
        """Bind the frozen control levels to the side prior and masked context classifier."""

        super().__init__()
        self.register_buffer("control_mass", control_mass)
        self.side = nn.Sequential(
            FixedConv(10, 64, 3), nn.ReLU(), *(Residual(64) for _ in range(3))
        )
        self.prior = FixedConv(64, SYMBOLS)
        self.embedding = nn.Embedding(SYMBOLS, 64)
        self.context = FixedConv(64, 48, 5)
        self.fusion = nn.Sequential(
            FixedConv(112, 96),
            nn.ReLU(),
            *(Residual(96) for _ in range(4)),
            FixedConv(96, SYMBOLS),
        )

    def anchors(self, side: Tensor) -> tuple[Tensor, Tensor]:
        """Return shared features and logits that have no access to any token."""

        shared = self.side(side)

        return shared, self.prior(shared)

    def others(self, shared: Tensor, ids: Tensor, mask: Tensor) -> Tensor:
        """Mask both ends of the 5x5 convolution before any subsequent spatial mixing."""

        book = features(self.embedding.weight)
        embedded = book[ids].permute(0, 3, 1, 2)
        context = self.context(embedded * mask) * ~mask

        return self.fusion(torch.cat((shared, context), dim=1))

    def forward(self, side: Tensor, ids: Tensor) -> Tensor:
        """Combine the two categorical heads in the original spatial order for fitting."""

        mask = checkerboard((ids.size(1), ids.size(2)), ids.device)
        shared, first = self.anchors(side)

        return torch.where(mask, first, self.others(shared, ids, mask))

    def integer_state(self) -> dict[str, Tensor]:
        """Export the exact scales used in training as CPU integer parameters."""

        result: dict[str, Tensor] = {}
        for name, value in self.state_dict().items():
            if name == "control_mass":
                result[name] = value.cpu()
                continue
            if name == "embedding.weight":
                scale, bound = SCALE, LIMIT
            elif name.endswith(".bias"):
                scale, bound = SCALE * WEIGHT_SCALE, LIMIT
            else:
                scale, bound = WEIGHT_SCALE, 0.5
            result[name] = (value.cpu().clamp(-bound, bound) * scale + 0.5).floor().int()

        return result

    @classmethod
    def load(cls, path: Path) -> Checkerboard:
        """Install the exported integer parameters without casting them to floating point."""

        state = torch.load(path, map_location="cpu", weights_only=True)
        if any(value.dtype != torch.int32 for value in state.values()):
            raise ValueError("Expected an exported integer entropy model.")
        with torch.device("meta"):
            model = cls(state["control_mass"]).requires_grad_(False)
        model.load_state_dict(state, assign=True)

        return model.eval()
