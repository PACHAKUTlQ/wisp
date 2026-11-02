from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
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
from .packet import COMPATIBLE, DENSE, SPARSE, TRANSFORM, Packet, Picture, fixed_bytes
from .people import compare_poses, locate, person_fields
from .residual import (
    apply_residuals,
    correct_people,
    encode_residuals,
    place_shapes,
    recover_actions,
)
from .selection import combine_costs, deviation, portfolio_costs
from .transform import apply_transform, proposals


class Candidate(NamedTuple):
    """Keep the selected fields and sender reconstruction together until serialization."""

    packet: Packet
    capacity: int
    image: Image.Image
    risk: Image.Image

    @property
    def body(self) -> bytes:
        """Serialize only the winning packet, including its final capacity check."""

        return self.packet.to_bytes(self.capacity)


def _post(reference: Tensor, candidate: Candidate, limit: int) -> list[Candidate]:
    """Fit the residual to the rounded output of the exact transmitted local corrections."""

    image = tensor(candidate.image)
    result: list[Candidate] = []
    for data in proposals(reference, image, limit - TRANSFORM.size):
        packet = replace(candidate.packet, transform=data, after_blend=True)
        corrected = to_image(apply_transform(image, data))
        result.append(Candidate(packet, candidate.capacity, corrected, candidate.risk))

    return result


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
    if not frame.after_blend:
        corrected = apply_transform(corrected, frame.transform)
    corrected = apply_anchors(corrected, frame.anchors)
    if frame.patches:
        corrected, mask = place_shapes(models, corrected, frame.patches)
        coverage = torch.maximum(coverage, mask)
    if frame.actions or frame.uses_actions:
        corrected, mask = recover_actions(corrected, frame.actions)
    else:
        corrected, mask = apply_residuals(models, corrected, frame.evidence)

    image, risk = blend(models, preview, base, corrected, torch.maximum(coverage, mask), 0.78)
    if frame.after_blend:
        image = to_image(apply_transform(tensor(image), frame.transform))

    return Decoded(image, risk)


@torch.no_grad()
def make_candidates(
    models: Models,
    reference: Tensor,
    budget: int,
    scene: Baseline,
    version: int,
    tokens: TokenStream | None = None,
) -> list[Candidate]:
    """Share calibration and appearance across the zero, pre-blend and post-blend trials."""

    indices, preview, geometry, controls = scene
    size = reference.size(-2), reference.size(-1)
    capacity = CAPACITY[budget]
    dense = version == DENSE
    if tokens is None:
        tokens = TokenStream.raw(indices)
    available = capacity - fixed_bytes(version, geometry, len(controls)) - tokens.cost
    mode = models.config.transform
    if models.config.vq == "isolate" or mode == "saved":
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
    people = person_fields(size, geometry)
    template = Packet(
        version, size, tokens, geometry, controls, calibration, grid, appearance, b"", b""
    )

    def finish(packet: Packet, observed: Tensor, mask: Tensor) -> Candidate:
        """Apply the same reliability model to every local observation set."""

        image, risk = blend(models, preview, base, observed, torch.maximum(coverage, mask), 0.78)

        return Candidate(packet, capacity, image, risk)

    def render(room: int, data: bytes = b"") -> Candidate:
        """Re-estimate anchors and patches after any transmitted pre-blend correction."""

        source = apply_transform(view, data)
        marks = room // (11 if dense else 12)
        anchors = color_anchors(reference, source, marks) if marks else b""
        observed, mask, evidence = encode_residuals(
            models,
            apply_anchors(source, anchors),
            reference,
            min(255 if dense else 127, (room - len(anchors)) // 4),
            people,
        )
        packet = replace(template, transform=data, anchors=anchors, evidence=evidence)

        return finish(packet, observed, mask)

    original = render(available)
    candidates = [original]
    if version in COMPATIBLE or mode in ("off", "saved") or available < TRANSFORM.size + 2:
        return candidates

    if mode in ("pre", "auto"):
        for data in proposals(reference, view, available - TRANSFORM.size):
            candidates.append(render(available - TRANSFORM.size - len(data), data))

    if mode in ("post", "auto"):
        packet = original.packet
        source = apply_anchors(view, packet.anchors)
        room = available - len(packet.anchors)

        def retain(count: int) -> Candidate:
            """Keep the best-ranked prefix of the original four-byte observations."""

            short = replace(packet, evidence=packet.evidence[:count])

            return finish(short, *apply_residuals(models, source, short.evidence))

        bare = retain(0) if packet.evidence else original
        for trial in _post(reference, bare, room):
            candidates.append(trial)
            free = room - TRANSFORM.size - len(trial.packet.transform)
            keep = min(len(packet.evidence), free // 4 * 4)
            if keep:
                candidates.extend(_post(reference, retain(keep), room - keep))

    return candidates


@torch.no_grad()
def choose(models: Models, reference: Tensor, budget: int, draft: Draft) -> Candidate:
    """Compare both side streams with identical quantized features and source-derived weights."""

    scene = (draft.indices, draft.preview, draft.geometry, draft.controls)

    return choose_scene(models, reference, budget, scene)


@torch.no_grad()
def choose_scene(models: Models, reference: Tensor, budget: int, scene: Baseline) -> Candidate:
    """Optimize corrections for the same live or cached discrete scene."""

    indices, _, geometry, controls = scene
    tokens = TokenStream.raw(indices)
    saved = models.config.transform == "saved"
    if saved and models.config.vq != "auto":
        raise ValueError("The saved-byte experiment requires --vq auto.")
    if models.config.vq != "raw":
        model = models.entropy
        if model is not None:
            size = reference.size(-2), reference.size(-1)
            side = SideInfo(size, geometry, controls)
            tokens = compress(tokens, side, model).choose(tokens)
        elif saved or models.config.vq == "isolate":
            raise ValueError("This allocation mode requires a trained entropy model.")
    groups = [
        make_candidates(models, reference, budget, scene, version, tokens)
        for version in (SPARSE, DENSE)
    ]
    baseline = [group[0] for group in groups]
    if saved:
        original = _rank(models, reference, geometry, baseline, 2)
        extra = _post(reference, original, tokens.savings)

        if not extra:
            return original

        return _rank(models, reference, geometry, [original, *extra], 1)
    trials = [trial for group in groups for trial in group[1:]]

    return _rank(models, reference, geometry, baseline + trials, 2)


def _rank(
    models: Models, reference: Tensor, geometry: bytes, candidates: list[Candidate], originals: int
) -> Candidate:
    """Keep the original visual objective and bound RGB error by its zero-stream winner."""

    images = [c.image for c in candidates]
    costs = deviation(models, to_image(reference), images, geometry)
    output = torch.cat([tensor(image) for image in images])
    weights = importance_map(
        reference, person_fields((reference.size(-2), reference.size(-1)), geometry)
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
    winner = int(costs[:originals].argmin())
    if len(candidates) > originals:
        difference = ((output - reference) * 255).round().long()
        errors = difference.square().sum((1, 2, 3)).tolist()
        ceiling = errors[winner]
        profile = candidates[winner].packet.profile
        for i in range(originals, len(candidates)):
            if models.config.transform == "post" and candidates[i].packet.profile != profile:
                continue
            if errors[i] <= ceiling and costs[i] < costs[winner]:
                winner = i

    return candidates[winner]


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
        make_candidates(models, tensor(ref), budget, scene, 0xBC + mode)[0]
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
