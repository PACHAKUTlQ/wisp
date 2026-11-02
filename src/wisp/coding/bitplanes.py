from __future__ import annotations

from collections.abc import Iterator
from math import comb
from typing import NamedTuple


class Point(NamedTuple):
    """Pair a complete sequence of passes with its reduction in squared error."""

    data: bytes
    gain: float


def _size(vacant: int, count: int, active: int) -> int:
    """Count whole bytes for the population, subset rank, signs and refinement bits."""

    rank_bits = (comb(vacant, count) - 1).bit_length()
    bits = vacant.bit_length() + rank_bits + count + active

    return (bits + 7) // 8


def prefixes(band: int, values: list[float], limit: int) -> Iterator[Point]:
    """Emit useful band prefixes from the highest occupied plane downward.

    Each pass starts with a four-bit band and a four-bit exponent. Positions
    are ranked among the still insignificant coefficients in colex order.
    """

    magnitude = [int(abs(v)) for v in values]
    top = max(magnitude).bit_length() - 1
    data = bytearray()
    best = 0.0
    for plane in range(top, -1, -1):
        step = 1 << plane
        active = vacant = count = rank = signs = refinement = 0
        gain = 0.0
        for value, q in zip(values, magnitude, strict=True):
            prefix = q >> plane
            if prefix:
                estimate = (prefix + 0.5) * step
                gain += estimate * (2 * abs(value) - estimate)
            if prefix >= 2:
                refinement |= (prefix & 1) << active
                active += 1
            else:
                if prefix:
                    signs |= int(value < 0) << count
                    count += 1
                    rank += comb(vacant, count)
                vacant += 1

        size = _size(vacant, count, active)
        if len(data) + 1 + size > limit:
            break

        word = (rank << count) | signs
        word = (word << active) | refinement
        word = (word << vacant.bit_length()) | count
        data.append((band << 4) | plane)
        data.extend(word.to_bytes(size, "little"))
        if gain > best:
            best = gain

            yield Point(bytes(data), gain)


def _read(data: bytes, offset: int, coefficients: list[int], step: int) -> int:
    """Decode one signed refinement pass in place and return the next byte offset."""

    vacant = [i for i, value in enumerate(coefficients) if not value]
    n = len(vacant)
    active = len(coefficients) - n
    width = n.bit_length()
    count = int.from_bytes(data[offset : offset + 2], "little") & ((1 << width) - 1)
    if count > n or not (active or count):
        raise ValueError("Invalid significance count.")

    end = offset + _size(n, count, active)
    if end > len(data):
        raise ValueError("Truncated transform pass.")

    word = int.from_bytes(data[offset:end], "little") >> width
    for i, value in enumerate(coefficients):
        if value:
            if word & 1:
                coefficients[i] += step if value > 0 else -step
            word >>= 1

    rank = word >> count
    if rank >= comb(n, count):
        raise ValueError("Invalid significance rank or padding.")

    position = n - 1
    for k in range(count, 0, -1):
        while comb(position, k) > rank:
            position -= 1
        rank -= comb(position, k)
        coefficients[vacant[position]] = -step if word & (1 << (k - 1)) else step
        position -= 1

    return end


def decode(data: bytes, sizes: list[int]) -> list[list[float]]:
    """Recover signed midpoints at the last transmitted precision of each band."""

    values = [[0] * n for n in sizes]
    steps = [0] * len(sizes)
    offset = 0
    while offset < len(data):
        tag = data[offset]
        band, step = tag >> 4, 1 << (tag & 15)
        if band >= len(sizes) or steps[band] not in (0, 2 * step):
            raise ValueError("Invalid transform band or plane order.")
        offset = _read(data, offset + 1, values[band], step)
        steps[band] = step

    return [
        [v + (step / 2 if v > 0 else -step / 2) if v else 0.0 for v in band]
        for band, step in zip(values, steps, strict=True)
    ]
