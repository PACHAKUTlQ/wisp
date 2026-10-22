from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

type Row = dict[str, str]


def digest(path: Path) -> str:
    """Hash large model files incrementally."""

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path: Path) -> list[Row]:
    """Read archive manifests with or without a UTF-8 byte order mark."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@contextmanager
def staged(path: Path) -> Generator[Path]:
    """Publish an intact file atomically on the destination filesystem."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    """Serialize run metadata in a stable, readable representation."""

    with staged(path) as tmp:
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def write_rows(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """Keep the field order of the first row and preserve historical CSV encoding."""

    if not records:
        return
    with staged(path) as tmp, tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
