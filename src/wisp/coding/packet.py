from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import torch
from torch import Tensor

from wisp.device import DEVICE
from wisp.types import Shape

from .color import calibration_shape, overhead
from .sampling import density_size

SPARSE = 0xE6
DENSE = 0xE7
COMPATIBLE = range(0xB0, 0xC0)


def encode_indices(indices: Tensor) -> bytes:
    """Serialize a rectangular grid in row-major order at the current eight-bit precision."""

    if (
        indices.ndim != 2
        or indices.numel() == 0
        or indices.is_floating_point()
        or indices.is_complex()
        or indices.min() < 0
        or indices.max() > 255
    ):
        raise ValueError("Expected unsigned byte indices.")

    return indices.detach().cpu().byte().contiguous().numpy().tobytes()


def decode_indices(data: bytes, shape: Shape) -> Tensor:
    """Copy the index bytes into writable storage owned by the resulting tensor."""

    return torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(shape).to(DEVICE)


@dataclass(frozen=True, slots=True)
class Picture:
    """Fields of one unpacked image. Shapes are height first, coordinates are x first."""

    version: int
    size: Shape
    indices: Tensor
    geometry: bytes
    controls: bytes
    calibration: bytes
    grid: Shape
    appearance: bytes
    anchors: bytes
    evidence: bytes
    patches: tuple[int, ...] = ()
    actions: tuple[int, ...] = ()
    padding: int = 0
    uses_actions: bool = False

    @property
    def mode(self) -> int:
        """Return the compatibility sampling mode or the joint sampling mode."""

        return (self.version - 0xB0) % 4 if self.version in COMPATIBLE else 2

    def to_bytes(self, capacity: int) -> bytes:
        """Serialize the active formats and preserve zero padding for archived bitstreams."""

        height, width = self.size
        rows, cols = self.indices.shape
        prefix = bytes(
            [
                self.version,
                width,
                height,
                cols,
                rows,
                len(self.geometry) // 5,
                len(self.anchors) // 4,
            ]
        )
        if self.version == DENSE:
            suffix = bytes([*self.grid, len(self.evidence) // 4])
        else:
            count = (
                len(self.actions)
                if self.actions or self.uses_actions
                else 128 + len(self.evidence) // 4
            )
            suffix = bytes([len(self.patches), count])
        body = b"".join(
            (
                prefix,
                suffix,
                self.geometry,
                self.controls,
                encode_indices(self.indices),
                self.calibration,
                self.appearance,
                self.anchors,
                b"".join(code.to_bytes(3, "big") for code in self.patches),
                b"".join(code.to_bytes(2, "big") for code in self.actions),
                self.evidence,
            )
        )
        if len(body) > capacity:
            raise ValueError(f"Picture uses {len(body)} bytes with capacity {capacity}.")

        return body.ljust(capacity, b"\0")

    @classmethod
    def parse(cls, body: bytes) -> Picture:
        """Read both current headers and all archived compatibility profiles with bounded slices."""

        if len(body) < 9 or body[0] not in (*COMPATIBLE, SPARSE, DENSE):
            raise ValueError("Unknown or truncated image header.")
        version, width, height, cols, rows, people, marks = body[:7]
        if (
            max(height, width) != 192
            or min(height, width) < 24
            or people > 6
            or not (5 <= cols <= 60 and 5 <= rows <= 60)
        ):
            raise ValueError("Invalid image geometry.")
        size = height, width
        mode = (version - 0xB0) % 4 if version in COMPATIBLE else 2
        if version == DENSE:
            if len(body) < 10 or not all(2 <= x <= 30 for x in body[7:9]):
                raise ValueError("Invalid contour grid.")
            grid = (body[7], body[8])
            calibration_bytes = 4 + (math.prod(grid) + 1) // 2
            patches, observations, actions = 0, body[9], 0
            offset = 10
        else:
            grid = calibration_shape(size)
            calibration_bytes = overhead(size)
            patches, code = body[7:9]
            if version == SPARSE and (patches or code < 128):
                raise ValueError("Invalid sparse header.")
            observations, actions = (code - 128, 0) if code >= 128 else (0, code)
            offset = 9

        def take(length: int) -> bytes:
            """Consume exactly one field, rejecting a truncated section before decoding."""

            nonlocal offset
            start = offset
            offset += length
            if offset > len(body):
                raise ValueError("Truncated picture field.")

            return body[start:offset]

        geometry = take(5 * people)
        controls = take(density_size(size) if mode else 0)
        indices = decode_indices(take(rows * cols), (rows, cols))
        calibration = take(calibration_bytes)
        look = take(4 * people)
        anchors = take(4 * marks)
        shapes = tuple(int.from_bytes(take(3), "big") for _ in range(patches))
        words = tuple(v for (v,) in struct.iter_unpack(">H", take(2 * actions)))
        evidence = take(4 * observations)
        if any(body[offset:]):
            raise ValueError("Nonzero padding.")

        return cls(
            version,
            size,
            indices,
            geometry,
            controls,
            calibration,
            grid,
            look,
            anchors,
            evidence,
            shapes,
            words,
            len(body) - offset,
            version in COMPATIBLE and body[8] < 128,
        )
