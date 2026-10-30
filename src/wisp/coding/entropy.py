from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from wisp.coding import rans
from wisp.coding.people import iter_people
from wisp.coding.sampling import control_shape
from wisp.models.entropy import SCALE, Checkerboard, checkerboard
from wisp.types import Shape

LENGTH = struct.Struct(">H")


def _axis(mass: Tensor, count: int, extent: int) -> tuple[Tensor, Tensor, Tensor]:
    """Estimate inverse sampling coordinates and local pixel spacing from a control marginal."""

    centers = 2 * torch.arange(count, dtype=torch.int64) + 1
    uniform = centers * SCALE // count - SCALE
    edges = mass.cumsum(0) * (2 * count)
    targets = centers * mass.sum()
    cells = torch.searchsorted(edges, targets)
    widths = mass[cells] * (2 * count)
    offsets = targets - (edges[cells] - widths)
    positions = extent * SCALE * (cells * widths + offsets) // (len(mass) * widths)
    spacing = extent * SCALE * mass.sum() // (count * len(mass) * mass[cells])

    return uniform, positions, spacing


@dataclass(frozen=True, slots=True)
class SideInfo:
    """Build integer entropy features from fields available before the first token."""

    size: Shape
    geometry: bytes
    controls: bytes

    def planes(self, shape: Shape, control_mass: Tensor) -> Tensor:
        """Use separable control quantiles as a deterministic proxy for the renderer's warp."""

        height, width = self.size
        rows, cols = shape
        h, w = control_shape(self.size)
        codes = [byte >> shift & 3 for byte in self.controls for shift in (6, 4, 2, 0)]
        labels = torch.tensor(codes[: h * w], dtype=torch.int64).view(h, w)
        mass = control_mass[labels]
        u, x, dx = _axis(mass.sum(0), cols, width)
        v, y, dy = _axis(mass.sum(1), rows, height)
        x, y = x[None, :], y[:, None]
        density = labels[y * h // (height * SCALE), x * w // (width * SCALE)]
        head = torch.zeros(shape, dtype=torch.int64)
        body = torch.zeros_like(head)
        for a, b, c, d, span in iter_people(self.geometry):
            radius = max(1, span) * SCALE
            distance = (x - a * SCALE).abs() + (y - b * SCALE).abs()
            torso = (2 * x - (a + c) * SCALE).abs() + (2 * y - (b + d) * SCALE).abs()
            head = torch.maximum(head, SCALE - 2 * SCALE * distance // radius)
            body = torch.maximum(body, SCALE - SCALE * torso // (radius + abs(d - b) * SCALE))

        channels = (
            u[None, :],
            v[:, None],
            2 * x // width - SCALE,
            2 * y // height - SCALE,
            dx[None, :] // 16,
            dy[:, None] // 16,
            (2 * density - 3) * SCALE // 3,
            torch.maximum(head, body),
            head,
            body,
        )

        return torch.stack(torch.broadcast_tensors(*channels)).int()


@dataclass(frozen=True, slots=True)
class TokenStream:
    """Keep the VQ lattice, payload and format-specific length cost together."""

    shape: Shape
    data: bytes
    compressed: bool = False

    @property
    def cost(self) -> int:
        """Count the complete VQ field, including its length prefix when present."""

        return len(self.data) + (LENGTH.size if self.compressed else 0)

    @property
    def savings(self) -> int:
        """Measure the available correction bytes relative to an eight-bit grid."""

        return math.prod(self.shape) - self.cost

    def to_bytes(self) -> bytes:
        """Prefix only compressed streams, keeping raw packets byte-compatible."""

        return LENGTH.pack(len(self.data)) + self.data if self.compressed else self.data

    @classmethod
    def raw(cls, indices: Tensor) -> TokenStream:
        """Copy a two-dimensional grid into row-major unsigned bytes."""

        values = indices.detach().cpu()
        if (
            values.is_floating_point()
            or values.is_complex()
            or values.min() < 0
            or values.max() > 255
        ):
            raise ValueError("Expected unsigned byte indices.")

        return cls((values.size(0), values.size(1)), values.byte().numpy().tobytes())

    def decode(self, side: SideInfo, model: Checkerboard | None) -> Tensor:
        """Recover the grid on the CPU, revealing only decoded anchors to the second pass."""

        if not self.compressed:
            return torch.frombuffer(bytearray(self.data), dtype=torch.uint8).view(self.shape)
        if model is None:
            raise ValueError("Compressed VQ requires the sender's entropy.pt. Select its --run.")

        decoder = rans.Decoder(self.data)
        planes = side.planes(self.shape, model.control_mass)[None]
        mask = checkerboard(self.shape, planes.device)
        shared, first = model.anchors(planes)
        ids = torch.zeros(self.shape, dtype=torch.long)

        def read(logits: Tensor, sites: Tensor) -> None:
            """Scatter a single decoded group in raster order."""

            values = decoder.read(rans.cdf(logits[0].permute(1, 2, 0)[sites]))
            ids[sites] = torch.frombuffer(bytearray(values), dtype=torch.uint8).long()

        read(first, mask)
        read(model.others(shared, ids[None], mask), ~mask)
        decoder.finish()

        return ids.byte()


@dataclass(frozen=True, slots=True)
class Trial:
    """Retain the candidate stream and quantized probability costs for rate measurements."""

    stream: TokenStream
    anchor_bits: float
    other_bits: float

    def choose(self, raw: TokenStream) -> TokenStream:
        """Keep the raw representation on ties, including all stream overhead."""

        return self.stream if self.stream.cost < raw.cost else raw


def compress(raw: TokenStream, side: SideInfo, model: Checkerboard) -> Trial:
    """Encode non-anchors then anchors on one stack so the receiver can decode anchors first."""

    ids = raw.decode(side, None).long()
    mask = checkerboard(raw.shape, ids.device)
    shared, first = model.anchors(side.planes(raw.shape, model.control_mass)[None])
    second = model.others(shared, ids[None], mask)

    def group(logits: Tensor, sites: Tensor) -> tuple[rans.CDF, rans.CDF, float]:
        """Gather actual coding intervals and sum their self-information in bits."""

        tables = rans.cdf(logits[0].permute(1, 2, 0)[sites])
        starts, counts = rans.intervals(tables, ids[sites].byte().numpy().tobytes())
        bits = float((rans.PRECISION - np.log2(counts)).sum())

        return starts, counts, bits

    a, fa, anchor_bits = group(first, mask)
    b, fb, other_bits = group(second, ~mask)
    data = rans.encode(np.concatenate((a, b)), np.concatenate((fa, fb)))

    return Trial(TokenStream(raw.shape, data, compressed=True), anchor_bits, other_bits)
