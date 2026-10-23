from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from wisp.image import blur_tensor, gradient, importance, luminance, magnitude, norm_rgb

if TYPE_CHECKING:
    from wisp.models.store import Models


def structure_loss(prediction: Tensor, reference: Tensor, people: Tensor) -> Tensor:
    """Balance color, directional agreement, texture and asymmetric contour errors."""

    predicted_edges = gradient(prediction)
    reference_edges = gradient(reference)

    def smooth_norm(d: Tensor) -> Tensor:
        """Compute the smoothed magnitude of a signed residual."""

        return (d.square() + 5.5e-05).sqrt()

    def high(v: Tensor) -> Tensor:
        """Extract the luminance residual above the local five-pixel mean."""

        return luminance(v) - blur_tensor(luminance(v), 5)

    def energy(v: Tensor) -> Tensor:
        """Estimate high-frequency amplitude over seven-pixel neighborhoods."""

        return (blur_tensor(high(v).square(), 7) + 9e-05).sqrt()

    weights = 1 + 0.83 * people[:, :1] + 0.59 * people[:, 1:] + 0.21 * (importance(reference) - 1)
    fake = (magnitude(predicted_edges) - F.max_pool2d(magnitude(reference_edges), 3, 1, 1)).relu()
    miss = (magnitude(reference_edges) - F.max_pool2d(magnitude(predicted_edges), 3, 1, 1)).relu()
    color = smooth_norm(norm_rgb(prediction - reference)).sum(1, True)
    edge = smooth_norm(predicted_edges - reference_edges).sum(1, True) + 0.62 * smooth_norm(
        high(prediction - reference)
    )
    loss = (
        color
        + edge
        + 1.05 * smooth_norm(energy(prediction) - energy(reference))
        + 1.6 * fake
        + 0.8 * miss
    )

    return (weights * loss)[:, :, 3:-3, 3:-3].mean()


def visual(models: Models, x: Tensor, src: Tensor) -> Tensor:
    """Accumulate differences between normalized sender features at four depths."""

    v = torch.cat([x, src])
    v = (v - v.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / 0.226
    total = x.new_zeros(())
    for j, op in enumerate(models.judge.features):
        v = op(v)
        if j in (1, 4, 7, 9):
            f = F.normalize(v, dim=1)
            total = total + (f[0] - f[1]).square().sum(0).mean()

    return total
