from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CORE = "R65/core64"
MODELS = {
    "weights/CoD_Lite_bpp_0_0312.pt": "backbone.pt",
    "weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth": "detector.pth",
    f"{CORE}/full.yaml": "backbone.yaml",
    "R65/guard.pt": "guard.pt",
    "R65/joint.pt": "prior.pt",
    "R65/shapes.npy": "shapes.npy",
    "R66/correction.pt": "correction.pt",
    "R66/density.pt": "density.pt",
    "R66/residual.npy": "residual.npy",
    "R67/joint67.pt": "joint.pt",
    "R67/terrain67.pt": "contours.pt",
    **{f"{CORE}/weights/{name}": name for name in ("alex_features.npz", "sq.pth", "lps.pth")},
}
TABLES = {
    "packets67": "packets",
    "scores67": "scores",
    "scores66": "previous",
    "scores65": "prior",
    "training67": "training",
    "gradients67": "gradients",
    "terrain_log": "contours",
    "nature_scores": "nature",
}
SOURCES = {
    f"{CORE}/source": "history",
    f"{CORE}/external": "external",
    "R65/fresh": "fresh",
    "R66/extra": "extra",
    f"{CORE}/train": "train",
}


def sha(path: Path) -> str:
    """Stream the source or destination file without loading it into memory."""

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entries(path: Path) -> list[dict[str, str]]:
    """Read the original split and packet schedules, preserving their order."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plan(root: Path) -> Iterator[tuple[Path, Path]]:
    """Select only runtime assets, reproducibility inputs, attribution and comparison tables."""

    for src, dst in MODELS.items():
        yield root / src, Path("models") / dst
    for src, dst in TABLES.items():
        yield root / "reference" / f"{src}.csv", Path("reference") / f"{dst}.csv"
    for src, dst in (
        ("R67/nature/meta.csv", "nature"),
        (f"{CORE}/annotations.csv", "history"),
        (f"{CORE}/split.csv", "split"),
        (f"{CORE}/scores.csv", "baselines"),
    ):
        yield root / src, Path("data") / f"{dst}.csv"
    for source, group in SOURCES.items():
        if group not in {"history", "train"}:
            yield root / source / "meta.csv", Path("data") / f"{group}.csv"
        for path in sorted((root / source).glob("*.png")):
            yield path, Path("data/images") / path.name
    split = entries(root / CORE / "split.csv")
    packets = entries(root / "reference/packets67.csv")
    training = {r["id"] for r in split if r["split"] in {"train", "validation"}}
    history = {r["id"] for r in packets}
    if len(training) != 66 or len(history) != 86 or len(packets) != 210 or training & history:
        raise ValueError("Incomplete or overlapping image schedules in the release.")
    for item in split:
        if item["split"] not in {"train", "validation"}:
            continue
        name, budget = item["id"], item["budget"]
        if not name.isalnum() or budget not in {"1000", "1100", "1680"}:
            raise ValueError(f"Invalid training entry for {name}.")
        yield root / "R66/poses" / f"{name}.json", Path("data/poses") / f"{name}.json"
        for folder, group in (("R65/draft", "draft"), ("R66/scales", "scales")):
            yield (
                root / folder / budget / f"{name}.npz",
                Path("data/cache") / group / budget / f"{name}.npz",
            )
    for item in packets:
        if not item["id"].isalnum() or item["budget"] not in {"1000", "1100", "1680"}:
            raise ValueError(f"Invalid packet entry for {item['id']}.")
        relative = Path(item["budget"]) / (item["id"] + ".wire")
        yield root / "reference/new" / relative, Path("reference/packets") / relative
    for name in ("LICENSE-CoD", "LICENSE-torchvision", "CoD-SOURCE.txt"):
        yield root / "weights" / name, Path("licenses") / name
    yield root / CORE / "co/upstream/LICENSE", Path("licenses/upstream-LICENSE")
    for name in ("index.json", "train.csv", "sources.csv"):
        yield root / CORE / name, Path("licenses/images") / name
    for path in sorted((root / CORE / "train_sources").iterdir()):
        if path.suffix in {".csv", ".md"}:
            yield path, Path("licenses/images/training") / path.name


def migrate(source: Path, target: Path, dry_run: bool) -> None:
    """Verify the source and publish a complete copy without changing or linking the old tree."""

    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("Source and destination must be separate trees.")
    if target.exists():
        raise FileExistsError(f"Refusing to replace an existing directory: {target}")
    checksums = {}
    archive = source / "SHA256SUMS"
    if archive.is_file():
        for line in archive.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                checksum, name = line.split(maxsplit=1)
                checksums[Path(name.removeprefix("*"))] = checksum.lower()
    files: dict[Path, tuple[Path, str]] = {}
    for path, dest in plan(source):
        if dest.is_absolute() or ".." in dest.parts or not path.resolve().is_relative_to(source):
            raise ValueError(f"Invalid source entry: {path}")
        if dest in files:
            raise ValueError(f"Duplicate destination: {dest}")
        value = sha(path)
        if checksums.get(path.relative_to(source), value) != value:
            raise ValueError(f"Source checksum mismatch: {path}")
        files[dest] = path, value
    for schedule in (source / CORE / "split.csv", source / "reference/packets67.csv"):
        for row in entries(schedule):
            if row.get("split", "train") in {"train", "validation"}:
                image = Path("data/images") / (row["id"] + ".png")
                if image not in files:
                    raise FileNotFoundError(f"Missing source photo for {image.name}.")
    for row in entries(source / "reference/packets67.csv"):
        relative = Path("reference/packets") / row["budget"] / (row["id"] + ".wire")
        packet, checksum = files[relative]
        if checksum != row["wire"] or packet.stat().st_size != int(row["budget"]):
            raise ValueError(f"Invalid reference packet {packet}.")
    for name, old in (("joint.pt", "joint67.pt"), ("contours.pt", "terrain67.pt")):
        if sha(source / "reference" / old) != files[Path("models") / name][1]:
            raise ValueError(f"Active and reference weights differ for {name}.")
    print(f"Selected {len(files)} files for {target}")
    if dry_run:
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "assets"
        manifest = {}
        for relative, (path, value) in files.items():
            out = stage / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
            if sha(out) != value:
                raise OSError(f"Copy verification failed: {relative}")
            manifest[relative.as_posix()] = value
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stage.rename(target)


def main() -> None:
    """Read only the configured asset destination. The migration needs Python's standard library."""

    parser = argparse.ArgumentParser(
        description="Copy the release assets into a standalone workspace."
    )
    parser.add_argument("--source", type=Path, default=ROOT / "src_old")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    data = json.loads(config.read_text(encoding="utf-8"))
    migrate(
        args.source.resolve(),
        (config.parent / data.get("assets", "assets")).resolve(),
        args.dry_run,
    )


if __name__ == "__main__":
    main()
