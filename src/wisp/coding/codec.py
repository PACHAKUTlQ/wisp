from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from wisp.config import Config
from wisp.image import (
    as_array,
    blur_tensor,
    gradient,
    luminance,
    magnitude,
    resize,
    tensor,
    to_image,
)
from wisp.models.calibration import adjusted, measure_calibration
from wisp.models.contours import calibrated, contour_shape, select_contours, texture_energy
from wisp.models.refinement import blend
from wisp.models.store import Models
from wisp.types import Baseline, Decoded, Detection, Draft

from .analysis import generate, importance_map, redraw
from .color import apply_anchors, calibration_shape, color_anchors
from .compatibility import adapter_strength, baseline_candidates, density, flow, render_prior
from .entropy import SideInfo, TokenStream, compress
from .framing import CAPACITY, pack, unpack
from .packet import COMPATIBLE, DENSE, SPARSE, Packet, Picture, fixed_bytes
from .people import compare_poses, locate, person_fields
from .residual import (
    apply_residuals,
    correct_people,
    encode_residuals,
    place_shapes,
    recover_actions,
)
from .selection import combine_costs, deviation, portfolio_costs


class Candidate(NamedTuple):
    """One complete packet body and the corresponding sender-side reconstruction."""

    body: bytes
    image: Image.Image
    risk: Image.Image


@torch.no_grad()
def restore_picture(models: Models, picture: Picture) -> Decoded:
    """Restore a picture from transmitted fields and the local model set alone."""

    frame, indices = picture.packet, picture.indices
    preview: Tensor
    legacy = frame.profile in COMPATIBLE
    if not legacy:
        preview = redraw(models, indices, frame.size, frame.geometry, frame.controls)
    elif frame.mode:
        forward, _ = flow(density(frame.size, frame.geometry, frame.controls, frame.mode))
        preview = render_prior(models, indices, frame.size, forward, adapter_strength(frame.mode))
    else:
        preview = models.prior.receive(indices, frame.size)
    if frame.profile == DENSE:
        base = calibrated(models, preview, frame.calibration, frame.grid)
    else:
        policy = (frame.profile - 0xB0) // 4 if legacy else 3
        base = adjusted(models, preview, frame.calibration, policy, frame.geometry)
    corrected, coverage, _ = correct_people(models, base, frame.geometry, stream=frame.appearance)
    corrected = apply_anchors(corrected, frame.anchors)
    if frame.patches:
        corrected, mask = place_shapes(models, corrected, frame.patches)
        coverage = torch.maximum(coverage, mask)
    if frame.actions or frame.uses_actions:
        corrected, mask = recover_actions(corrected, frame.actions)
    else:
        corrected, mask = apply_residuals(models, corrected, frame.evidence)

    return Decoded(*blend(models, preview, base, corrected, torch.maximum(coverage, mask), 0.78))


@torch.no_grad()
def make_candidate(
    models: Models,
    reference: Tensor,
    budget: int,
    scene: Baseline,
    version: int,
    tokens: TokenStream | None = None,
) -> Candidate:
    """Allocate the remaining room in wire order, then render exactly the chosen corrections."""

    indices, preview, geometry, controls = scene
    size = reference.size(-2), reference.size(-1)
    capacity = CAPACITY[budget]
    dense = version == DENSE
    if tokens is None:
        tokens = TokenStream.raw(indices)
    available = capacity - fixed_bytes(version, geometry, len(controls)) - tokens.cost
    if models.config.vq == "isolate":
        available -= tokens.savings
    if dense:
        if available < 6:
            raise ValueError("No space for contour labels.")
        grid = contour_shape(size, available - 4, models.config.contour_share)
        calibration, base = select_contours(models, reference, preview, grid)
    else:
        grid = calibration_shape(size)
        calibration = measure_calibration(models, reference, preview)
        base = adjusted(models, preview, calibration, 3, geometry)
    available -= len(calibration)
    if available < 0:
        raise ValueError("Correction budget exceeded.")
    view, coverage, appearance = correct_people(models, base, geometry, ref=reference)
    anchors = color_anchors(reference, view, available // (11 if dense else 12))
    observed, mask, evidence = encode_residuals(
        models,
        apply_anchors(view, anchors),
        reference,
        min(255 if dense else 127, (available - len(anchors)) // 4),
        person_fields(size, geometry),
    )
    packet = Packet(
        version, size, tokens, geometry, controls, calibration, grid, appearance, anchors, evidence
    )
    image, risk = blend(models, preview, base, observed, torch.maximum(coverage, mask), 0.78)

    return Candidate(packet.to_bytes(capacity), image, risk)


@torch.no_grad()
def choose(models: Models, reference: Tensor, budget: int, draft: Draft) -> Candidate:
    """Compare both side streams with identical quantized features and source-derived weights."""

    scene = (draft.indices, draft.preview, draft.geometry, draft.controls)
    tokens = TokenStream.raw(draft.indices)
    if models.config.vq != "raw":
        model = models.entropy
        if model is not None:
            size = reference.size(-2), reference.size(-1)
            side = SideInfo(size, draft.geometry, draft.controls)
            tokens = compress(tokens, side, model).choose(tokens)
        elif models.config.vq == "isolate":
            raise ValueError("Isolated VQ comparison requires a trained entropy model.")
    candidates = [
        make_candidate(models, reference, budget, scene, version, tokens)
        for version in (SPARSE, DENSE)
    ]
    images = [c.image for c in candidates]
    costs = deviation(models, to_image(reference), images, draft.geometry)
    output = torch.cat([tensor(image) for image in images])
    weights = importance_map(
        reference, person_fields((reference.size(-2), reference.size(-1)), draft.geometry)
    )
    actual, target = gradient(output), gradient(reference)

    def energy(image: Tensor) -> Tensor:
        """Estimate local contrast in a seven-pixel window."""

        return texture_energy(luminance(image) - blur_tensor(luminance(image), 5), 7)

    error = (
        magnitude(actual - target)
        + 1.7 * (magnitude(actual) - F.max_pool2d(magnitude(target), 3, 1, 1)).relu()
        + 1.6 * (magnitude(target) - F.max_pool2d(magnitude(actual), 3, 1, 1)).relu()
        + (energy(output) - energy(reference)).abs()
    )
    costs += as_array((weights * error).mean((1, 2, 3))) * 145

    return candidates[int(costs.argmin())]


def compatible_choice(
    models: Models,
    frame: Image.Image,
    detections: Sequence[Detection],
    budget: int,
    draft: Draft,
    current: Candidate,
) -> Candidate:
    """Compare the current picture to the best compatible candidate and break ties in its favor."""

    ref = resize(frame)
    options = baseline_candidates(models, frame, budget, detections)
    candidates = [
        make_candidate(models, tensor(ref), budget, scene, 0xBC + mode)
        for mode, scene in enumerate(options)
    ]
    values = deviation(models, ref, [option.image for option in candidates], options[1][2])
    previous = candidates[int(values.argmin())]
    visual = portfolio_costs(models, ref, previous.image, current.image, draft.geometry)
    pose = compare_poses(models, detections, previous.image, current.image)
    scores = combine_costs(visual, pose)

    return current if scores[1] <= scores[0] else previous


class Codec:
    """Single-image API sharing only fixed weights and the agreed session context."""

    def __init__(self, config: Config, run: str | None = None) -> None:
        """Bind model caches to this instance and select optional candidate weights."""

        self.models = Models(config, run)
        self.config = config

    def encode(
        self,
        image: Image.Image,
        session: int,
        *,
        budget: int | None = None,
        compatible: bool = False,
    ) -> bytes:
        """Encode a full field of view into one WISP packet, optionally ranking compatible modes."""

        limit = self.config.budget if budget is None else budget
        if limit not in CAPACITY:
            raise ValueError("Unsupported packet budget.")
        frame = resize(image, 512)
        reference = resize(frame)
        if min(reference.size) < 24:
            raise ValueError("Aspect ratio exceeds the format limit.")
        detections = locate(self.models, frame)
        draft = generate(self.models, frame, limit, detections, self.config.passes)
        result = choose(self.models, tensor(reference), limit, draft)
        if compatible:
            result = compatible_choice(self.models, frame, detections, limit, draft, result)

        return pack(result.body, limit, session)

    def inspect(self, wire: bytes, session: int, *, budget: int | None = None) -> Packet:
        """Parse a packet without loading neural weights, including recovered row groups."""

        return Packet.parse(unpack(wire, len(wire) if budget is None else budget, session))

    def decode(self, wire: bytes, session: int, *, budget: int | None = None) -> Decoded:
        """Produce RGB and risk from the packet alone using the configured model pair."""

        packet = self.inspect(wire, session, budget=budget)
        model = self.models.entropy if packet.tokens.compressed else None

        return restore_picture(self.models, packet.picture(model))
