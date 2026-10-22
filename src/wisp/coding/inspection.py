from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from wisp.image import as_array
from wisp.io import write_json
from wisp.models.store import Models
from wisp.types import FloatArray, Shape

from .compatibility import density
from .framing import CAPACITY
from .packet import COMPATIBLE, DENSE, Picture
from .people import iter_people, overlay, person_fields
from .sampling import control_shape, unpack_density


def observation_centers(frame: Picture) -> list[Shape]:
    """Locate the centers of explicit residuals, grid actions and chroma observations."""

    stride = (frame.size[1] + 5) // 6
    tiles = [w // 16384 for w in frame.patches] + [w // 64 for w in frame.actions]
    points = [(i % stride * 6 + 3, i // stride * 6 + 3) for i in tiles]
    for data, offset in ((frame.evidence, 3), (frame.anchors, 0)):
        points.extend((data[i] + offset, data[i + 1] + offset) for i in range(0, len(data), 4))

    return points


def sampling_map(models: Models, frame: Picture) -> FloatArray:
    """Recover relative sampling density using the algorithm selected by the packet header."""

    if frame.version in COMPATIBLE:
        if frame.mode == 0:
            return np.ones(frame.size, dtype=np.float32)

        return density(frame.size, frame.geometry, frame.controls, frame.mode)
    labels = unpack_density(frame.controls, control_shape(frame.size))
    fields = person_fields(frame.size, frame.geometry)

    return as_array(models.joint.density(labels, fields))[0, 0]


def inspect(models: Models, frame: Picture, budget: int, output: Path) -> Path:
    """Save the decoded spatial metadata, geometry overlay and density preview."""

    points = observation_centers(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    overlay(frame.size, frame.geometry, points).save(str(output) + ".geometry.png")
    values = (sampling_map(models, frame) * 85).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(values).save(str(output) + ".density.png")
    target = Path(str(output) + ".json")
    mode = (
        "compatible"
        if frame.version in COMPATIBLE
        else "phase"
        if frame.version == DENSE
        else "sparse"
    )
    fields = {
        "shape": frame.size,
        "version": hex(frame.version),
        "mode": mode,
        "coords": list(iter_people(frame.geometry)),
        "sparse": points,
        "controls": len(frame.controls),
        "vq": frame.indices.numel(),
        "calibration": len(frame.calibration),
        "grid": frame.grid,
        "appearance": len(frame.appearance),
        "markers": len(frame.anchors),
        "evidence": len(frame.evidence),
        "padding": frame.padding,
        "body": CAPACITY[budget],
    }
    write_json(target, fields)

    return target
