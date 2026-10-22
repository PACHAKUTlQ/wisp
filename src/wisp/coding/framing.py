from __future__ import annotations

import hashlib
import hmac
import itertools
import struct
from collections.abc import Iterable
from typing import NamedTuple


class Profile(NamedTuple):
    """Physical row width, row count per group, group count and padded body capacity."""

    width: int
    rows: int
    groups: int
    capacity: int


PROFILES = {
    1000: Profile(100, 10, 1, 726),
    1100: Profile(110, 10, 1, 806),
    1680: Profile(105, 8, 2, 1140),
}
CAPACITY = {budget: profile.capacity for budget, profile in PROFILES.items()}


def _field_tables() -> tuple[list[int], list[int]]:
    """Build the W44 byte-field logarithm and repeated exponent tables."""

    exp = [0] * 510
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 256:
            x ^= 285
    exp[255:] = exp[:255]

    return (exp, log)


_EXP, _LOG = _field_tables()


def _mul(x: int, y: int) -> int:
    """Multiply two byte-field elements, handling the additive identity separately."""

    return _EXP[_LOG[x] + _LOG[y]] if x and y else 0


def _div(x: int, y: int) -> int:
    """Divide two field elements and reject a zero denominator."""

    if not y:
        raise ZeroDivisionError("GF(256) division by zero")

    return _EXP[(_LOG[x] - _LOG[y]) % 255] if x else 0


def scale_row(i: int, x: bytes) -> bytes:
    """Multiply each byte by a common field element for weighted parity."""

    return bytes(_mul(i, c) for c in x)


def checksums(data: bytes | bytearray) -> bytes:
    """Compute the ordinary and position-weighted check symbols for one row."""

    check_a = check_b = 0
    for j, x in enumerate(data):
        check_a ^= x
        check_b ^= _mul(j + 1, x)

    return bytes((check_a, check_b))


def repair(frame: bytes) -> tuple[bytes, int]:
    """Correct a single damaged symbol and strip the two row check bytes."""

    b = bytearray(frame)
    check_a, check_b = checksums(b[:-2])
    check_a ^= b[-2]
    check_b ^= b[-1]
    if check_a == check_b == 0:
        return (bytes(b[:-2]), 0)
    if check_a and check_b:
        k = _div(check_b, check_a) - 1
        if not 0 <= k < len(b) - 2:
            raise ValueError("uncorrectable")
        b[k] ^= check_a

    return (bytes(b[:-2]), 1)


def xor_rows(xs: Iterable[bytes], w: int) -> bytes:
    """Combine fixed-width rows by exclusive OR, preserving leading zero bytes."""

    a = 0
    for x in xs:
        a ^= int.from_bytes(x, "big")

    return a.to_bytes(w, "big")


def parity(parts: dict[int, bytes], w: int, weighted: bool = False) -> bytes:
    """Compute the ordinary or weighted erasure row for an indexed group."""

    return xor_rows((scale_row(i + 1, v) if weighted else v for i, v in parts.items()), w)


def _context(key: bytes, job: str, width: int, count: int) -> tuple[bytes, bytes]:
    """Bind a picture identifier, row width and data row count to a routing hint."""

    if len(key) != 32 or not 1 <= count <= 14 or (not 86 <= width <= 125):
        raise ValueError("context")
    r = int(job[1:], 16)
    domain = struct.pack(">BBQ", width, count, r)

    return (domain, hmac.digest(key, b"FV44R" + domain, "sha256")[:4])


def tag(key: bytes, domain: bytes, x: bytes) -> bytes:
    """Compute the truncated group tag over the context and length-prefixed body."""

    return hmac.digest(key, b"FV44M" + domain + x, "sha256")[:16]


def _encode_group(job: str, raw: bytes, key: bytes, width: int) -> list[bytes]:
    """Frame one picture group with two parity rows and per-row checks."""

    if not 26 <= len(raw) <= 1000 or not 86 <= width <= 125:
        raise ValueError("length")
    payload_size = width - 7
    count = (len(raw) + 18 + payload_size - 1) // payload_size
    domain, hint = _context(key, job, width, count)
    a = struct.pack(">H", len(raw)) + raw
    a = (a + tag(key, domain, a)).ljust(payload_size * count, b"\x00")
    rows = {i: a[i * payload_size : i * payload_size + payload_size] for i in range(count)}
    frames = []
    for i, check_b in enumerate(
        [*rows.values(), parity(rows, payload_size), parity(rows, payload_size, True)]
    ):
        piece = hint + bytes([count * 16 + i]) + check_b
        frames.append(piece + checksums(piece))

    return frames


def reconstruct(seen: dict[int, bytes], count: int, payload_size: int) -> tuple[bytes, int]:
    """Blend selected responses and apply the shared final sharpening step."""

    rows = {i: u for i, u in seen.items() if i < count}
    missing = [i for i in range(count) if i not in rows]
    if missing:
        if count in seen:
            check_a = xor_rows([seen[count], parity(rows, payload_size)], payload_size)
        if count + 1 in seen:
            check_b = xor_rows([seen[count + 1], parity(rows, payload_size, True)], payload_size)
        i = missing[0]
        if len(missing) == 1:
            rows[i] = check_a if count in seen else scale_row(_div(1, i + 1), check_b)
        else:
            j = missing[1]
            rows[i] = scale_row(
                _div(1, i + 1 ^ j + 1), xor_rows((check_b, scale_row(j + 1, check_a)), payload_size)
            )
            rows[j] = xor_rows((check_a, rows[i]), payload_size)

    return (b"".join(rows[i] for i in range(count)), len(missing))


def _decode_group(job: str, wire: bytes, key: bytes, width: int) -> tuple[bytes, int, int, int]:
    """Verify a complete group after row repair and bounded erasure recovery."""

    if not 86 <= width <= 125 or not wire or len(wire) % width or (len(wire) > 64 * width):
        raise ValueError("shape")
    payload_size = width - 7
    groups = {}
    blocked = set()
    repaired = 0
    for pos in range(0, len(wire), width):
        try:
            piece, r = repair(wire[pos : pos + width])
        except ValueError:
            continue
        count, i = divmod(piece[4], 16)
        if not 1 <= count <= 14 or i >= count + 2 or (count, i) in blocked:
            continue
        domain, hint = _context(key, job, width, count)
        if not hmac.compare_digest(hint, piece[:4]):
            continue
        seen = groups.setdefault(count, {})
        if seen.setdefault(i, piece[5:]) != piece[5:]:
            del seen[i]
            blocked.add((count, i))
        repaired += r
    for count, seen in sorted(groups.items()):
        if len(seen) < count:
            continue
        domain, _ = _context(key, job, width, count)
        for ids in itertools.combinations(sorted(seen), count):
            code, missing = reconstruct({i: seen[i] for i in ids}, count, payload_size)
            n = int.from_bytes(code[:2], "big")
            if (
                not 26 <= n <= 1000
                or (n + 18 + payload_size - 1) // payload_size != count
                or any(code[n + 18 :])
            ):
                continue
            if hmac.compare_digest(tag(key, domain, code[: n + 2]), code[n + 2 : n + 18]):
                return (code[2 : n + 2], count + 2, missing, repaired)
    raise ValueError("incomplete or unauthenticated W44")


def _session(budget: int, job: int, key: bytes | None) -> tuple[int, int, int, list[str], bytes]:
    """Resolve the row profile and group identifiers for a shared session number."""

    if type(budget) is not int or budget not in PROFILES:
        raise ValueError("Unknown packet budget")
    if type(job) is not int or not 0 <= job < 2**64:
        raise ValueError("Expected unsigned 64-bit picture identifier")
    size, rows, groups, total = PROFILES[budget]
    ids = [f"p{job ^ i << 60:016x}" for i in range(groups)]
    # The release uses a public test key for repeatability. It provides no secrecy.
    if key is None:
        key = hashlib.sha256(("local-r57true-" + ids[0]).encode()).digest()
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("Expected 32-byte W44 key")

    return (size, rows, total // groups, ids, key)


def pack(body: bytes, b: int, job: int, *, key: bytes | None = None) -> bytes:
    """Pack exactly CAPACITY[b] bytes. Include codec padding before calling."""

    size, _rows, step, ids, secret = _session(b, job, key)
    if not isinstance(body, bytes) or len(body) != CAPACITY[b]:
        raise ValueError(f"Expected exactly {CAPACITY[b]} body bytes")
    out = b"".join(
        (
            row
            for i, name in enumerate(ids)
            for row in _encode_group(name, body[i * step : (i + 1) * step], secret, size)
        )
    )
    if len(out) != b:
        raise RuntimeError("Unexpected W44 packet length")

    return out


def unpack(wire: bytes, b: int, job: int, *, key: bytes | None = None) -> bytes:
    """Recover a full body from concatenated received rows, in any order."""

    size, rows, step, ids, secret = _session(b, job, key)
    if not isinstance(wire, bytes) or not wire or len(wire) > b or len(wire) % size:
        raise ValueError("Invalid packet length")
    parts = []
    for name in ids:
        body, full_rows, _, _ = _decode_group(name, wire, secret, size)
        if len(body) != step or full_rows != rows:
            raise ValueError("Wrong W44 body profile")
        parts.append(body)

    return b"".join(parts)
