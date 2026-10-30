from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from wisp.models.entropy import LIMIT, SCALE, SYMBOLS

type CDF = NDArray[np.int64]

PRECISION = 16
TOTAL = 1 << PRECISION
LOWER = 1 << 23
STATE_BYTES = 4


@cache
def _exponential() -> NDArray[np.int64]:
    """Tabulate exp(-k / SCALE) in Q24 with a fixed integer recurrence."""

    # The [2/2] Pade approximant to exp(-1 / SCALE) advances a Q48 accumulator.
    numerator = 12 * SCALE**2 - 6 * SCALE + 1
    denominator = 12 * SCALE**2 + 6 * SCALE + 1
    value = 1 << 48
    table = []
    for _ in range(2 * LIMIT * SCALE + 1):
        table.append((value + (1 << 23)) >> 24)
        value = (value * numerator + denominator // 2) // denominator

    return np.array(table, dtype=np.int64)


def cdf(logits: Tensor) -> CDF:
    """Allocate one count per symbol and divide the rest by cumulative integer mass."""

    scores = logits.numpy()
    weights = _exponential()[scores.max(axis=1, keepdims=True) - scores]
    cumulative = weights.cumsum(axis=1, dtype=np.int64)
    boundaries = np.empty((len(scores), SYMBOLS + 1), dtype=np.int64)
    boundaries[:, 0] = 0
    boundaries[:, 1:] = cumulative * (TOTAL - SYMBOLS) // cumulative[:, -1:] + np.arange(
        1, SYMBOLS + 1
    )

    return boundaries


def intervals(tables: CDF, symbols: bytes) -> tuple[CDF, CDF]:
    """Gather the half-open intervals assigned to the observed symbols."""

    rows = np.arange(len(symbols))
    ids = np.frombuffer(symbols, dtype=np.uint8).astype(np.intp)
    starts = tables[rows, ids]

    return starts, tables[rows, ids + 1] - starts


def encode(starts: CDF, frequencies: CDF) -> bytes:
    """Push symbols in reverse decoding order and flush a single little-endian state."""

    state = LOWER
    emitted = bytearray()
    for start, freq in zip(starts[::-1].tolist(), frequencies[::-1].tolist(), strict=True):
        threshold = ((LOWER >> PRECISION) << 8) * freq
        while state >= threshold:
            emitted.append(state & 255)
            state >>= 8
        quotient, remainder = divmod(state, freq)
        state = (quotient << PRECISION) + start + remainder

    return state.to_bytes(STATE_BYTES, "little") + emitted[::-1]


class Decoder:
    """Continue the same byte-normalized rANS state across both checkerboard passes."""

    def __init__(self, data: bytes) -> None:
        """Read the initial state and reject streams outside the normalization interval."""

        self.data = data
        self.offset = STATE_BYTES
        self.state = int.from_bytes(data[:STATE_BYTES], "little")
        if len(data) < STATE_BYTES or not LOWER <= self.state < LOWER << 8:
            raise ValueError("Invalid rANS state.")

    def read(self, tables: CDF) -> bytes:
        """Decode a row-major group of symbols using one CDF per site."""

        result = bytearray()
        for row in tables:
            slot = self.state & (TOTAL - 1)
            symbol = int(row.searchsorted(slot, side="right")) - 1
            start = int(row[symbol])
            freq = int(row[symbol + 1]) - start
            self.state = freq * (self.state >> PRECISION) + slot - start
            while self.state < LOWER:
                if self.offset == len(self.data):
                    raise ValueError("Truncated rANS stream.")
                self.state = (self.state << 8) | self.data[self.offset]
                self.offset += 1
            result.append(symbol)

        return bytes(result)

    def finish(self) -> None:
        """Require the initial encoder state and exact consumption of the VQ payload."""

        if self.state != LOWER or self.offset != len(self.data):
            raise ValueError("Invalid rANS termination or mismatched entropy model.")
