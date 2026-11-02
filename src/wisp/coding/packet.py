from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from torch import Tensor

from wisp.device import DEVICE
from wisp.models.entropy import Checkerboard
from wisp.types import Shape

from .color import calibration_shape, overhead
from .entropy import LENGTH, SideInfo, TokenStream
from .rans import STATE_BYTES
from .sampling import density_size

SPARSE = 0xE6
DENSE = 0xE7
COMPATIBLE = range(0xB0, 0xC0)
COMPRESSED = {SPARSE: 0xE8, DENSE: 0xE9}
PROFILES = {version: profile for profile, version in COMPRESSED.items()}
EXTENDED = {SPARSE: 0xEA, DENSE: 0xEB, 0xE8: 0xEC, 0xE9: 0xED}
ORIGINAL = {extended: version for version, extended in EXTENDED.items()}
TRANSFORM = struct.Struct(">H")
PREFIX = struct.Struct(">7B")
SPARSE_FIELDS = struct.Struct(">2B")
DENSE_FIELDS = struct.Struct(">3B")


def fixed_bytes(profile: int, geometry: bytes, control_bytes: int) -> int:
    """Reserve header, geometry, density and two appearance words per person."""

    suffix = DENSE_FIELDS if profile == DENSE else SPARSE_FIELDS

    return PREFIX.size + suffix.size + len(geometry) + control_bytes + 4 * (len(geometry) // 5)


@dataclass(frozen=True, slots=True)
class Packet:
    """Represent wire fields independently of the weights needed to recover the VQ grid."""

    profile: int
    size: Shape
    tokens: TokenStream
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
    transform: bytes = b""
    after_blend: bool = False

    @property
    def version(self) -> int:
        """Signal the profile, VQ coding and optional transform field."""

        version = COMPRESSED[self.profile] if self.tokens.compressed else self.profile
        if self.transform and version not in EXTENDED:
            raise ValueError("This profile cannot carry a transform.")

        return EXTENDED[version] if self.transform else version

    @property
    def mode(self) -> int:
        """Return the compatibility sampling mode or the joint sampling mode."""

        return (self.profile - 0xB0) % 4 if self.profile in COMPATIBLE else 2

    def allocation(self) -> dict[str, int | float]:
        """Report complete stream sizes, separating token counts from transmitted bytes."""

        count = math.prod(self.tokens.shape)

        return {
            "header": PREFIX.size + (DENSE_FIELDS if self.profile == DENSE else SPARSE_FIELDS).size,
            "geometry": len(self.geometry),
            "controls": len(self.controls),
            "vq": self.tokens.cost,
            "vq_tokens": count,
            "vq_bpt": 8 * self.tokens.cost / count,
            "vq_saved": self.tokens.savings,
            "vq_compressed": int(self.tokens.compressed),
            "calibration": len(self.calibration),
            "appearance": len(self.appearance),
            "transform": TRANSFORM.size + len(self.transform) if self.transform else 0,
            "transform_post": int(self.after_blend),
            "markers": len(self.anchors),
            "patches": 3 * len(self.patches),
            "actions": 2 * len(self.actions),
            "evidence": len(self.evidence),
            "padding": self.padding,
        }

    def picture(self, model: Checkerboard | None = None) -> Picture:
        """Decode only the token stream and transfer its indices to the image renderer."""

        indices = self.tokens.decode(SideInfo(self.size, self.geometry, self.controls), model)

        return Picture(self, indices.to(DEVICE))

    def to_bytes(self, capacity: int) -> bytes:
        """Serialize the selected streams and pad only after checking their combined size."""

        prefix = PREFIX.pack(
            self.version,
            *self.size[::-1],
            *self.tokens.shape[::-1],
            len(self.geometry) // 5,
            len(self.anchors) // 4,
        )
        if self.profile == DENSE:
            suffix = DENSE_FIELDS.pack(*self.grid, len(self.evidence) // 4)
        else:
            count = (
                len(self.actions)
                if self.actions or self.uses_actions
                else 128 + len(self.evidence) // 4
            )
            suffix = SPARSE_FIELDS.pack(len(self.patches), count)
        descriptor = b""
        if self.transform:
            descriptor = TRANSFORM.pack((len(self.transform) << 1) | int(self.after_blend))
        body = b"".join(
            (
                prefix,
                suffix,
                self.geometry,
                self.controls,
                self.tokens.to_bytes(),
                self.calibration,
                self.appearance,
                descriptor,
                self.transform,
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
    def parse(cls, body: bytes) -> Packet:
        """Split all active and archived formats without loading any neural weights."""

        offset = 0

        def take(length: int) -> bytes:
            """Consume one bounded field without interpreting the remaining padding."""

            nonlocal offset
            start = offset
            offset += length
            if offset > len(body):
                raise ValueError("Truncated picture field.")

            return body[start:offset]

        version, width, height, cols, rows, people, marks = PREFIX.unpack(take(PREFIX.size))
        extended = version in ORIGINAL
        version = ORIGINAL.get(version, version)
        profile = PROFILES.get(version, version)
        if profile not in (*COMPATIBLE, SPARSE, DENSE):
            raise ValueError("Unknown image profile.")
        if (
            max(height, width) != 192
            or min(height, width) < 24
            or people > 6
            or not (5 <= cols <= 60 and 5 <= rows <= 60)
        ):
            raise ValueError("Invalid image geometry.")
        size = height, width
        mode = (profile - 0xB0) % 4 if profile in COMPATIBLE else 2
        if profile == DENSE:
            h, w, observations = DENSE_FIELDS.unpack(take(DENSE_FIELDS.size))
            if not (2 <= h <= 30 and 2 <= w <= 30):
                raise ValueError("Invalid contour grid.")
            grid = (h, w)
            calibration_bytes = 4 + (math.prod(grid) + 1) // 2
            patches, actions, uses_actions = 0, 0, False
        else:
            grid = calibration_shape(size)
            calibration_bytes = overhead(size)
            patches, code = SPARSE_FIELDS.unpack(take(SPARSE_FIELDS.size))
            if profile == SPARSE and (patches or code < 128):
                raise ValueError("Invalid sparse header.")
            observations, actions = (code - 128, 0) if code >= 128 else (0, code)
            uses_actions = code < 128

        geometry = take(5 * people)
        controls = take(density_size(size) if mode else 0)
        compressed = version in PROFILES
        length = rows * cols
        if compressed:
            (length,) = LENGTH.unpack(take(LENGTH.size))
            if length < STATE_BYTES or length + LENGTH.size >= rows * cols:
                raise ValueError("Invalid compressed VQ length.")
        tokens = TokenStream((rows, cols), take(length), compressed)
        calibration = take(calibration_bytes)
        look = take(4 * people)
        transform = b""
        after_blend = False
        if extended:
            (descriptor,) = TRANSFORM.unpack(take(TRANSFORM.size))
            if descriptor >> 1 < 2:
                raise ValueError("Invalid transform length.")
            transform = take(descriptor >> 1)
            after_blend = bool(descriptor & 1)
        anchors = take(4 * marks)
        shapes = tuple(int.from_bytes(take(3), "big") for _ in range(patches))
        words = tuple(v for (v,) in struct.iter_unpack(">H", take(2 * actions)))
        evidence = take(4 * observations)
        if any(body[offset:]):
            raise ValueError("Nonzero padding.")

        return cls(
            profile,
            size,
            tokens,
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
            uses_actions,
            transform,
            after_blend,
        )


@dataclass(frozen=True, slots=True)
class Picture:
    """Bind the parsed packet to its losslessly recovered renderer indices."""

    packet: Packet
    indices: Tensor
