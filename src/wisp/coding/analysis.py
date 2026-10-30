from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from wisp.coding.color import overhead
from wisp.coding.framing import CAPACITY
from wisp.coding.packet import SPARSE, fixed_bytes
from wisp.coding.people import encode_people, person_fields
from wisp.coding.sampling import (
    context,
    control_shape,
    density_size,
    jacobian,
    pack_density,
    preprocess,
    transport,
    unpack_density,
)
from wisp.image import (
    blur_tensor,
    gradient,
    importance,
    interpolate,
    luminance,
    magnitude,
    norm_rgb,
    pool_to,
    resize,
    tensor,
    warp,
)
from wisp.models.joint import JointModel
from wisp.types import Detection, Draft, Shape, Statistics

if TYPE_CHECKING:
    from wisp.models.store import Models


def plan(reference: Tensor, detections: Sequence[Detection], budget: int) -> tuple[Shape, bytes]:
    """Reserve correction bytes and choose the closest grid aspect ratio for this budget."""

    size = (reference.size(-2), reference.size(-1))
    height, width = size
    people = encode_people(detections, size, 6)
    remaining = CAPACITY[budget] - fixed_bytes(SPARSE, people, density_size(size)) - overhead(size)
    target = remaining - int(0.075 * CAPACITY[budget])
    grids = [
        (x, y) for y in range(5, 60) for x in range(5, 60) if target - 46 <= x * y <= target + 16
    ]
    columns, rows = min(
        grids,
        key=lambda t: (
            (t[0] * t[1] / target - 1) ** 2 + 1.24 * math.log(t[0] * height / (t[1] * width)) ** 2
        ),
    )

    return ((columns, rows), people)


def derivative_cost(
    models: Models, prediction: Tensor, reference: Tensor, weight: Tensor
) -> Tensor:
    """Score local color, contour and feature errors for a rendered proposal."""

    def power(t: Tensor) -> Tensor:
        """Sum squared errors across channels while retaining the spatial dimensions."""

        return t.square().sum(1, True)

    residual = norm_rgb(prediction - reference)
    predicted_gradient = gradient(prediction)
    source_gradient = gradient(reference)
    loss = (
        power(residual)
        + 0.62 * power(blur_tensor(residual, 5))
        + 0.95 * power(residual - blur_tensor(residual, 5))
        + 2.6 * power(predicted_gradient - source_gradient)
    )

    def rms(t: Tensor) -> Tensor:
        """Estimate local root mean square contrast after removing the low frequencies."""

        return (
            blur_tensor((luminance(t) - blur_tensor(luminance(t), 5)).square(), 7) + 0.00015
        ).sqrt()

    added = (
        magnitude(predicted_gradient) - F.max_pool2d(magnitude(source_gradient), 3, 1, 1)
    ).relu()
    missing = (
        magnitude(source_gradient) - F.max_pool2d(magnitude(predicted_gradient), 3, 1, 1)
    ).relu()
    excess = rms(prediction) - rms(reference)
    loss = (
        loss + 1.2 * excess.square() + 3.3 * added.square() + 1.9 * missing.square() + 0.0018
    ).sqrt()
    cost = (
        loss
        + 0.38
        * (
            power(predicted_gradient - source_gradient)
            / (blur_tensor(power(source_gradient), 5) + 0.002)
            + 0.22
        ).sqrt()
        * 0.095
    )
    features = (
        torch.cat([reference, prediction])
        - prediction.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / 0.226
    for j, op in enumerate(models.judge.features):
        features = op(features)
        if j in (1, 4, 7, 9):
            normalized = F.normalize(features, dim=1)
            cost = cost + (0.044 if j == 1 else 0.018) * interpolate(
                power(normalized[1:] - normalized[:1]), (prediction.size(-2), prediction.size(-1))
            )
        if j == 9:
            break

    return cost * weight


def importance_map(reference: Tensor, people: Tensor) -> Tensor:
    """Give coherent contours, distinctive colors and detected people additional weight."""

    edges = gradient(reference)
    coherence = magnitude(blur_tensor(edges, 7)) / (0.006 + blur_tensor(magnitude(edges), 7))

    return (1 + 0.28 * coherence + 0.26 * (importance(reference) - 1)) * (
        1 + 0.9 * people[:, :1] + 0.59 * people[:, 1:]
    )


def polish(
    models: Models,
    model: JointModel,
    features: Tensor,
    conditions: Tensor,
    forward: Tensor,
    backward: Tensor,
    reference: Tensor,
    people: Tensor,
    passes: int = 2,
) -> tuple[Tensor, Tensor, list[Statistics], int]:
    """Rank discrete substitutions by gradient and accept them only after local reconstruction."""

    table = model.table()
    logits, options = model.logits(features, conditions)
    prior = models.distances(features)
    k = 12
    distances, neighbors = prior.topk(k, largest=False)
    base = options[:, :, 0]
    current = options.gather(-1, logits.argmax(-1, keepdim=True))[..., 0]
    initial = current
    alternatives = table[neighbors]
    weights = importance_map(reference, people)
    rows, columns = features.shape[:2]

    def evaluate(embeddings: Tensor) -> Tensor:
        """Return the differentiable reconstruction cost at each warped grid position."""

        scene = model.project(embeddings, conditions, forward, 8)
        errors = derivative_cost(models, scene, reference, weights)

        return pool_to(
            warp(blur_tensor(errors, 5), backward, (reference.size(-2), reference.size(-1))),
            (rows, columns),
        )[0, 0]

    trace = []
    for iteration in range(passes):
        with torch.enable_grad():
            embeddings = table[current].detach().requires_grad_(True)
            before = evaluate(embeddings)
            (derivative,) = torch.autograd.grad(before.mean(), embeddings)
        delta = (
            derivative[:, :, None, :] * (embeddings.detach()[:, :, None, :] - alternatives)
        ).sum(-1)
        delta /= delta.square().mean().sqrt().clamp(min=1e-10)
        scores = -distances / 8
        scores[:, :, :6] = scores[:, :, :6] + 0.8 * (logits + prior.gather(-1, options) / 6)
        rank = scores + (1.95 if iteration == 0 else 2.8) * delta.clamp(-3.8, 3.8)
        rank -= 0.44 * (neighbors != current[:, :, None]).float() * iteration
        proposal = neighbors.gather(-1, rank.argmax(-1, keepdim=True))[..., 0]
        after = evaluate(table[proposal])
        margin = before.detach() - after
        accepted = (
            margin + 0.44 * blur_tensor(margin[None, None])[0, 0] > 0.009 * before.detach()
        ) & (proposal != current)
        trace.append(
            (
                int((current != proposal).sum()),
                int(accepted.sum()),
                float(before.detach().mean()),
                float(after.mean()),
            )
        )
        current = torch.where(accepted, proposal, current)

    return initial, current, trace, int((current != base).sum())


class Selection(NamedTuple):
    """Retain both token grids and the maps needed for an optional sender preview."""

    initial: Tensor
    indices: Tensor
    controls: bytes
    conditions: Tensor
    forward: Tensor
    backward: Tensor
    history: list[Statistics]
    edits: int


@torch.no_grad()
def select_grid(
    models: Models,
    model: JointModel,
    frame: Image.Image,
    reference: Tensor,
    grid: Shape,
    geometry: bytes,
    passes: int,
) -> Selection:
    """Use the same width-first grid and quantized controls for cache generation and sending."""

    size = reference.size(-2), reference.size(-1)
    people = person_fields(size, geometry)
    labels = model.labels(reference, people)
    controls = pack_density(labels)
    density = model.density(unpack_density(controls, control_shape(size)), people)
    forward, backward = transport(density)
    conditions = context(people, density, backward, grid[::-1])
    features = preprocess(
        models, tensor(resize(frame, 320)), backward, (grid[1] * 16, grid[0] * 16)
    )
    initial, indices, history, edits = polish(
        models, model, features, conditions, forward, backward, reference, people, passes
    )

    return Selection(initial, indices, controls, conditions, forward, backward, history, edits)


@torch.no_grad()
def generate(
    models: Models,
    frame: Image.Image,
    budget: int,
    detections: Sequence[Detection],
    passes: int = 2,
    override: JointModel | None = None,
) -> Draft:
    """Render the final discrete choices and report deformation and refinement statistics."""

    model = override if override is not None else models.joint
    reference = tensor(resize(frame))
    grid, geometry = plan(reference, detections, budget)
    result = select_grid(models, model, frame, reference, grid, geometry, passes)
    preview = model.project(model.table()[result.indices], result.conditions, result.forward, 16)

    return Draft(
        result.indices,
        preview,
        geometry,
        result.controls,
        result.edits,
        result.history,
        float(min(jacobian(result.forward).min(), jacobian(result.backward).min())),
    )


@torch.no_grad()
def redraw(
    models: Models,
    indices: Tensor,
    size: Shape,
    geometry: bytes,
    controls: bytes,
    model: JointModel | None = None,
) -> Tensor:
    """Render the exact transmitted grid using only geometry, controls and frozen weights."""

    model = models.joint if model is None else model
    people = person_fields(size, geometry)
    density = model.density(unpack_density(controls, control_shape(size)), people)
    forward, backward = transport(density)
    conditions = context(people, density, backward, (indices.size(0), indices.size(1)))

    return model.project(model.table()[indices.long()], conditions, forward, 16)
