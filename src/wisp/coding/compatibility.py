from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import gaussian_filter as gf
from torch import Tensor
from torch.nn import functional as F

from wisp.coding.baseline import baseline_grid, decisions, guidance, uniform_features
from wisp.coding.framing import CAPACITY
from wisp.coding.people import encode_people, person_fields
from wisp.coding.sampling import control_shape, density_size, feature_shape, inputs
from wisp.device import DEVICE
from wisp.image import (
    as_array,
    blur_tensor,
    importance,
    interpolate,
    luma_array,
    luminance,
    norm_rgb,
    pool_to,
    resize,
    rgb,
    tensor,
    warp,
)
from wisp.types import Baseline, Detection, FloatArray, Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def measure_density(models: Models, src: Tensor, people: bytes) -> bytes:
    """Quantize the compatibility sampler output to two bits per control point."""

    hw = (src.size(-2), src.size(-1))
    p = person_fields(hw, people)
    x = inputs(src, p, feature_shape(hw))
    gain = models.rate(x)
    spread = gain.std().clamp(min=0.18)
    r = pool_to((gain - gain.mean()) / spread, control_shape(hw))
    q = (1.5 + 1.08 * r).round().long().clamp(0, 3).flatten()
    q = F.pad(q, (0, -len(q) % 4))

    return bytes((q.cpu().view(-1, 4) @ torch.tensor([64, 16, 4, 1])).tolist())


def density(hw: Shape, people: bytes, payload: bytes, style: int = 1) -> FloatArray:
    """Reconstruct the compatibility density using the mode-specific person weights."""

    shape = control_shape(hw)
    code = torch.tensor([b >> i & 3 for b in payload for i in (6, 4, 2, 0)], dtype=torch.float32)[
        : math.prod(shape)
    ].view(1, 1, *shape)
    p = as_array(person_fields(hw, people)[0])
    heat = F.interpolate(code, hw, mode="bicubic", align_corners=False)[0, 0].numpy() - 1.5
    amp, h, t = {0: (0, 0, 0), 1: (0.245, 1.35, 0.94), 2: (0.115, 1.05, 0.7), 3: (0.35, 2.25, 1.5)}[
        style
    ]
    mass = np.exp(amp * heat) + gaussian_filter(p[0], 2) * h + gaussian_filter(p[1], 3) * t
    mass = np.clip(mass / mass.mean(), 0.53, 3.25)

    return mass / mass.mean()


def flow(rho: FloatArray) -> tuple[Tensor, Tensor]:
    """Integrate the legacy Poisson field in both directions with the original SciPy transforms."""

    h, w = rho.shape
    k, j = np.indices(rho.shape, dtype="d")
    eigenvalues = 4 * np.sin(np.pi * k / (2 * h)) ** 2 + 4 * np.sin(np.pi * j / (2 * w)) ** 2
    eigenvalues[0, 0] = 1
    potential = idctn(-dctn(rho.astype("d") - 1, norm="ortho") / eigenvalues, norm="ortho")
    gradient = np.stack(np.gradient(np.pad(potential, 1, mode="edge")))[:, 1:-1, 1:-1]
    origin = np.indices(rho.shape, dtype="d")

    def move(reverse: bool) -> Tensor:
        """Trace either the analysis or synthesis displacement from pixel centers."""

        coordinates = origin.copy()

        def fetch(grid: FloatArray, u: FloatArray) -> FloatArray:
            """Interpolate the velocity field at the current integration time and coordinates."""

            return map_coordinates(grid, u, order=1, mode="nearest")

        for t in range(10):
            alpha = (t + 0.5) / 10.0
            if reverse:
                alpha = 1 - alpha
            denom = fetch(rho, coordinates) * (1 - alpha) + alpha
            coordinates += (
                (-0.1 if reverse else 0.1)
                * np.stack([fetch(a, coordinates) for a in gradient])
                / denom
            )
        offsets = coordinates - origin
        offsets[0, [0, -1]] = 0
        offsets[1, :, [0, -1]] = 0

        return torch.from_numpy(offsets[::-1].astype("f")).to(DEVICE)[None]

    return (move(False), move(True))


def deformed(models: Models, frame: Image.Image, ab: Shape, back: Tensor) -> Tensor:
    """Extract features after warping the source into compatibility grid coordinates."""

    a, c = ab
    x = warp(tensor(resize(frame, 320)), back, (c * 16, a * 16))
    v = as_array(x[0].permute(1, 2, 0)) * 255
    l = luma_array(v)
    t = rgb(v + np.clip(0.17 * (l - gf(l, 1.06)), -14, 14)[..., None])

    return models.backbone.y_embedder.encoder(tensor(t))[0].permute(1, 2, 0).contiguous()


def render_prior(models: Models, idx: Tensor, hw: Shape, forward: Tensor, alpha: float) -> Tensor:
    """Render a compatibility grid with the chosen adapter strength and inverse warp."""

    m = models.renderer(alpha)
    v = m.receive(idx, (idx.size(0) * 16, idx.size(1) * 16))
    high = warp(v, forward, (hw[0] * 3, hw[1] * 3))

    return interpolate(high, hw)


def allocate(
    models: Models, frame: Image.Image, b: int, det: Sequence[Detection], style: int
) -> tuple[Shape, Shape, bytes, bytes]:
    """Allocate person records and density controls for one compatibility grid."""

    small = resize(frame)
    hw = small.size[::-1]
    ab = baseline_grid(small.size, CAPACITY[b])
    reserve = CAPACITY[b] - ab[0] * ab[1] - density_size(hw) - 15
    geo = encode_people(det, hw, min(6, max(1, reserve // 15)))
    info = measure_density(models, tensor(small), geo)

    return (hw, ab, geo, info)


def adapter_strength(style: int) -> float:
    """Return the release synthesis scale for a transmitted sampling mode."""

    return {0: 1.0, 1: 0.48, 2: 0.83, 3: 0.34}[style]


@torch.no_grad()
def mesh_candidate(
    models: Models, frame: Image.Image, budget: int, detections: Sequence[Detection], style: int = 1
) -> Baseline:
    """Encode a nonuniform compatibility grid using learned candidate scores."""

    size, grid, geometry, controls = allocate(models, frame, budget, detections, style)
    mass = density(size, geometry, controls, style)
    forward, back = flow(mass)
    features = deformed(models, frame, grid, back)
    logits, ids = models.prior.decisions(
        features, models.backbone.y_embedder.bottleneck.embedding.weight, None
    )
    prior = models.distances(features).gather(-1, ids)
    change = logits + prior / 6.0
    scores = -prior / 6.0 + 0.38 * (change - change[:, :, :1]).clamp(-0.46, 0.46)
    indices = ids.gather(-1, scores.argmax(-1, keepdim=True))[:, :, 0]
    view = render_prior(models, indices, size, forward, adapter_strength(style))

    return (indices, view, geometry, controls)


def match(models: Models, x: Tensor, ref: Tensor, fg: Tensor) -> Tensor:
    """Measure weighted appearance and contour errors for a compatible reconstruction."""

    def g(u: Tensor) -> Tensor:
        """Compute gradients on low-pass luminance before evaluating contour alignment."""

        return torch.cat(torch.gradient(blur_tensor(luminance(u)), dim=(2, 3)), 1)

    def pow2(t: Tensor) -> Tensor:
        """Reduce squared residuals across channels for each position."""

        return t.square().sum(1, True)

    def rms(u: Tensor) -> Tensor:
        """Estimate local root mean square contrast after removing the low frequencies."""

        d = luminance(u)

        return (blur_tensor((d - blur_tensor(d)) ** 2, 7) + 9e-05).sqrt()

    a = g(ref)
    z = g(x)
    ghost = F.relu(z.norm(dim=1, keepdim=True) - F.max_pool2d(a.norm(dim=1, keepdim=True), 3, 1, 1))
    diff = norm_rgb(x - ref)
    err = (
        pow2(diff)
        + 0.61 * pow2(blur_tensor(diff, 5))
        + 0.5 * pow2(diff - blur_tensor(diff))
        + 2.2 * pow2(z - a)
        + 2.4 * (rms(x) - rms(ref)) ** 2
        + 1.8 * ghost**2
    )
    cost = (err + 0.003).sqrt()
    a = torch.cat([ref, x])
    a = (a - a.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / 0.226
    for j, op in enumerate(models.judge.features):
        a = op(a)
        if j in (1, 4, 7):
            f = F.normalize(a, dim=1)
            cost = cost + (0.055 if j == 1 else 0.024) * interpolate(
                pow2(f[:1] - f[1:]), (ref.size(-2), ref.size(-1))
            )
        if j == 7:
            break

    return cost * fg


def refine(
    models: Models,
    features: Tensor,
    ref: Tensor,
    geometry: bytes,
    forward: Tensor,
    back: Tensor,
    style: int,
) -> Tensor:
    """Use a local decoder gradient to propose and verify compatible token replacements."""

    renderer = models.renderer(adapter_strength(style))
    base = models.backbone.y_embedder.bottleneck.embedding.weight
    size = (ref.size(-2), ref.size(-1))
    rows, columns = features.shape[:2]
    shift, ids = models.prior.decisions(features, base, ref)
    prior = models.distances(features).gather(-1, ids)
    metric = -prior / 6 + 0.63 * (shift + prior / 6 - (shift + prior / 6)[:, :, :1]).clamp(
        -0.44, 0.44
    )
    book = (base + renderer.book)[ids]
    people = person_fields(size, geometry)
    weights = importance(ref).sqrt() * (1 + 0.72 * people[:, 1:] + 0.4 * people[:, :1])

    def evaluate(v: Tensor) -> Tensor:
        """Render a proposal and map its distortion back to the candidate grid."""

        out = renderer.synth(v, (rows * 8, columns * 8), 8, 1)
        im = interpolate(warp(out, forward, (size[0] * 2, size[1] * 2)), size)
        cost = match(models, im, ref, weights)

        return pool_to(warp(blur_tensor(cost, 5), back, size), (rows, columns))[0, 0]

    with torch.enable_grad():
        z = book[:, :, 0].detach().requires_grad_(True)
        begin = evaluate(z)
        (grad,) = torch.autograd.grad(begin.mean(), z)
    scores = (grad[:, :, None, :] * (book[:, :, :1] - book)).sum(-1)
    scores = scores / (1e-10 + scores.square().mean().sqrt())
    choice = (metric + 1.36 * scores.clamp(-3, 3)).argmax(-1)
    proposed = ids.gather(-1, choice[:, :, None])[:, :, 0]
    root = ids[:, :, 0]
    after = evaluate((base + renderer.book)[proposed])
    gain = begin.detach() - after
    take = gain + 0.32 * blur_tensor(gain[None, None])[0, 0] > 0.016 * begin.detach()

    return torch.where(take, proposed, root)


@torch.no_grad()
def guided(
    models: Models, frame: Image.Image, budget: int, detections: Sequence[Detection], style: int
) -> Baseline:
    """Generate a compatibility candidate with gradient-guided substitutions."""

    size, grid, geometry, controls = allocate(models, frame, budget, detections, style)
    mass = density(size, geometry, controls, style)
    forward, back = flow(mass)
    ref = tensor(resize(frame))
    features = deformed(models, frame, grid, back)
    indices = refine(models, features, ref, geometry, forward, back, style)

    return (
        indices,
        render_prior(models, indices, size, forward, adapter_strength(style)),
        geometry,
        controls,
    )


def uniform_candidate(models: Models, frame: Image.Image, budget: int) -> tuple[Tensor, Tensor]:
    """Rebuild the original unwarped draft used in cache generation and comparison."""

    small = resize(frame)
    ref = tensor(small)
    features = uniform_features(models, frame, baseline_grid(small.size, CAPACITY[budget]))
    derivative = guidance(models, features, ref)
    with torch.no_grad():
        indices, _stats = decisions(models, models.prior, features, ref, derivative)

        return (indices, models.prior.receive(indices, (ref.size(-2), ref.size(-1))))


def baseline_candidates(
    models: Models, frame: Image.Image, budget: int, detections: Sequence[Detection]
) -> list[Baseline]:
    """Return the uniform, mesh and guided alternatives in wire mode order."""

    optimized = guided(models, frame, budget, detections, 2)
    indices, preview = uniform_candidate(models, frame, budget)

    return [
        (indices, preview, optimized[2], b""),
        mesh_candidate(models, frame, budget, detections, 1),
        optimized,
    ]
