from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from wisp.coding.framing import pack, unpack
from wisp.coding.packet import DENSE, SPARSE, Picture
from wisp.config import Config
from wisp.io import digest, rows
from wisp.models.store import BASE_SHA, DETECTOR_SHA
from wisp.training.data import Dataset


@dataclass(frozen=True, slots=True)
class Entry:
    """Identify a scheduled receipt independently of the file name used in a run."""

    name: str
    budget: int
    session: int
    packet: Path
    checksum: str


def schedule(assets: Path) -> list[Entry]:
    """Read the historical schedule without inventing missing image and budget combinations."""

    reference = assets / "reference"
    result: list[Entry] = []
    keys: set[tuple[str, int]] = set()
    for row in rows(reference / "packets.csv"):
        name, budget = row["id"], int(row["budget"])
        if not name.isalnum() or (name, budget) in keys:
            raise ValueError(f"Invalid or repeated schedule entry for {name}, {budget}.")
        keys.add((name, budget))
        path = reference / "packets" / str(budget) / f"{name}.wire"
        result.append(Entry(name, budget, int(row["job"]), path, row["wire"]))

    return result


def check(config: Config) -> dict[str, int]:
    """Check migrated files, model identities, split isolation and byte-exact packet round trips."""

    root = config.assets
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != checksum:
            raise ValueError(f"Asset verification failed for {name}.")
    for name, expected in (("backbone.pt", BASE_SHA), ("detector.pth", DETECTOR_SHA)):
        if manifest.get(f"models/{name}") != expected:
            raise ValueError(f"Incorrect release checkpoint for {name}.")
    data = Dataset(root / "data")
    fit, validation = data.split(), data.split(validation=True)
    entries = schedule(root)
    groups = [{k for k, _ in tasks} for tasks in (fit, validation)]
    groups.append({entry.name for entry in entries})
    if (
        [len(g) for g in groups] != [60, 6, 86]
        or len(set.union(*groups)) != 152
        or len(entries) != 210
    ):
        raise ValueError("Incomplete or overlapping release splits.")
    for key in set.union(*groups):
        if f"data/images/{key}.png" not in manifest:
            raise ValueError(f"Missing image {key}.")
    for key, budget in fit + validation:
        for name in (
            f"poses/{key}.json",
            f"cache/draft/{budget}/{key}.npz",
            f"cache/scales/{budget}/{key}.npz",
        ):
            if f"data/{name}" not in manifest:
                raise ValueError(f"Missing training input {name}.")
    for entry in entries:
        wire = entry.packet.read_bytes()
        if len(wire) != entry.budget or digest(entry.packet) != entry.checksum:
            raise ValueError(f"Invalid archived packet {entry.packet}.")
        body = unpack(wire, entry.budget, entry.session)
        picture = Picture.parse(body)
        if (
            picture.version not in (DENSE, SPARSE)
            or pack(picture.to_bytes(len(body)), entry.budget, entry.session) != wire
        ):
            raise ValueError(f"Archive round trip failed for {entry.packet}.")

    return {
        "files": len(manifest),
        "training": len(fit),
        "validation": len(validation),
        "packets": len(entries),
    }
