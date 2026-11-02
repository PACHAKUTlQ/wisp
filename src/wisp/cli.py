from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from wisp.coding.framing import CAPACITY
from wisp.config import Config


def parser() -> argparse.ArgumentParser:
    """Build the single command surface without loading Torch or any image assets."""

    root = argparse.ArgumentParser(
        prog="wisp", description="Encode, decode and train low-rate image models."
    )
    root.add_argument("--config", type=Path, default=Path("config.json"))
    root.add_argument(
        "--device",
        default=os.environ.get("WISP_DEVICE", "auto"),
        help="Execution device: auto, cpu, cuda or cuda:N.",
    )
    root.add_argument(
        "--vq",
        choices=("auto", "raw", "isolate"),
        help="Use recovered bytes, send raw indices, or keep recovered bytes as padding.",
    )
    root.add_argument(
        "--transform",
        choices=("auto", "off", "pre", "post", "saved"),
        help="Select transform placement or spend only the recovered VQ bytes.",
    )
    root.set_defaults(dataset=None, limit=None, run=None, compatible=False)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check all migrated assets and archived packets.")
    prepare = commands.add_parser(
        "prepare", help="Index source images and create fixed dataset partitions."
    )
    prepare.add_argument("--seed", type=int, default=6724)
    prepare.add_argument("--groups", type=Path, help="Optional path-to-group CSV.")
    summary = commands.add_parser("dataset", help="Summarize a prepared image dataset.")
    summary.add_argument("--dataset", type=Path)
    cache = commands.add_parser("cache-entropy", help="Cache frozen VQ grids for an entropy run.")
    cache.add_argument("run")
    cache.add_argument("--base-run", help="Use an existing image model run as the frozen pair.")
    cache.add_argument("--dataset", type=Path)
    cache.add_argument(
        "--counts",
        type=int,
        nargs=3,
        default=[4000, 500, 500],
        metavar=("LHQ", "FLOOD", "WILDFIRE"),
    )
    cache.add_argument("--validation-limit", type=int, help="Maximum validation images per source.")
    cache.add_argument(
        "--shard",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        default=(0, 1),
        help="Process one zero-based shard of an initialized cache run.",
    )
    entropy = commands.add_parser("train-entropy", help="Fit the checkerboard model from cache.")
    entropy.add_argument("run")
    entropy.add_argument("--epochs", type=int, default=12)
    entropy.add_argument("--batch-size", type=int, default=32)
    entropy.add_argument("--lr", type=float, default=0.001)
    rate = commands.add_parser("rate", help="Measure coded bytes and VQ latency on validation.")
    rate.add_argument("run")
    for name, description in (
        ("send", "Encode a photo into one packet."),
        ("compat-send", "Compare compatible and current encoders before choosing a packet."),
        ("recv", "Recover an RGB image and its error map."),
        ("inspect", "Extract packet metadata and spatial overlays."),
    ):
        codec = commands.add_parser(name, help=description)
        if name == "inspect":
            codec.add_argument("--metadata-only", action="store_true", help="Skip image overlays.")
        codec.add_argument("input", type=Path)
        codec.add_argument("output", type=Path)
        codec.add_argument("--session", type=int, required=True)
        codec.add_argument(
            "--budget",
            type=int,
            choices=tuple(CAPACITY),
            help="Defaults to the configured budget for sending and file size for receiving.",
        )
        codec.add_argument(
            "--run", help="Use a named training run instead of the released weights."
        )
    for name, description in (
        ("replay", "Train from the original initialization and compare weights."),
        ("rebuild", "Recreate the training caches before replay."),
        ("tune", "Fine-tune the released model in a new run."),
        ("resume", "Continue a saved fine-tuning run."),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("run")
        if name == "tune":
            command.add_argument("--dataset", type=Path, help="Use a custom dataset manifest.")
        if name in {"tune", "resume"}:
            command.add_argument("--limit", type=int, help="Cumulative optimizer step limit.")
    for name in ("validate", "feedback"):
        validation = commands.add_parser(
            name,
            help="Score development photos "
            + ("with packet refinement." if name == "feedback" else "before refinement."),
        )
        validation.add_argument("--run", required=True)
        validation.add_argument("--split", choices=("validation", "test"), default="validation")
        validation.add_argument("--source")
        validation.add_argument("--limit", type=int, help="Maximum number of images.")
        if name == "feedback":
            validation.add_argument(
                "--cached", action="store_true", help="Replay the entropy validation grids."
            )
    for name in ("archive", "compare"):
        evaluation = commands.add_parser(
            name,
            help="Score archived packets."
            if name == "archive"
            else "Encode, independently decode and score photos.",
        )
        selection = evaluation.add_mutually_exclusive_group()
        selection.add_argument("--ids", nargs="+", default=["y06"])
        selection.add_argument("--all", action="store_true")
        evaluation.add_argument("--budgets", nargs="+", type=int, choices=tuple(CAPACITY))
        if name == "compare":
            evaluation.add_argument("--run")
            evaluation.add_argument("--compatible", action="store_true")
    pairs = commands.add_parser(
        "pairs", help="Compare a score table with matched historical results."
    )
    pairs.add_argument("table", type=Path)
    pairs.add_argument("--seed", type=int, default=676743)
    pairs.add_argument("--repetitions", type=int, default=5000)

    return root


def picture_command(config: Config, args: argparse.Namespace) -> Path:
    """Run a file operation using the same codec as the in-memory API."""

    from PIL import Image

    from wisp.coding.codec import Codec
    from wisp.coding.inspection import inspect
    from wisp.io import staged

    codec = Codec(config, args.run)
    source: Path = args.input
    output: Path = args.output
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must differ.")
    if args.command in {"send", "compat-send"}:
        with Image.open(source) as image:
            wire = codec.encode(
                image, args.session, budget=args.budget, compatible=args.command == "compat-send"
            )
        with staged(output) as target:
            target.write_bytes(wire)
    else:
        wire = source.read_bytes()
        if args.command == "inspect":
            picture = codec.inspect(wire, args.session, budget=args.budget)

            return inspect(
                codec.models,
                picture,
                args.budget or len(wire),
                output,
                metadata_only=args.metadata_only,
            )
        result = codec.decode(wire, args.session, budget=args.budget)
        with staged(output) as target:
            result.image.save(target, format="PNG")
        with staged(Path(str(output) + ".risk.png")) as target:
            result.risk.save(target, format="PNG")

    return output


def dispatch(config: Config, args: argparse.Namespace) -> Path | str:
    """Route each command to its implementation, leaving argument parsing outside library code."""

    match args.command:
        case "send" | "recv" | "inspect" | "compat-send":
            return picture_command(config, args)
        case "check":
            from wisp.evaluation.archive import check

            return json.dumps(check(config))
        case "prepare":
            from wisp.dataset import prepare

            return prepare(config.assets, seed=args.seed, groups=args.groups)
        case "dataset":
            from wisp.dataset import ImageDataset

            manifest = args.dataset or config.assets / "datasets" / "field" / "manifest.csv"
            data = ImageDataset(config.assets, manifest)

            return json.dumps(data.summary(), indent=2)
        case "cache-entropy":
            from wisp.training.tokens import cache_tokens

            return cache_tokens(
                config,
                args.run,
                base_run=args.base_run,
                dataset=args.dataset,
                counts=args.counts,
                validation_limit=args.validation_limit,
                shard_index=args.shard[0],
                shard_count=args.shard[1],
            )
        case "train-entropy":
            from wisp.training.entropy import train_entropy

            return train_entropy(
                config, args.run, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
            )
        case "rate":
            from wisp.evaluation.rate import evaluate_rate

            return evaluate_rate(config, args.run)
        case "tune" | "resume" | "replay" | "rebuild":
            from wisp.training.engine import train

            return train(
                config,
                args.run,
                args.command,
                dataset=args.dataset,
                limit=args.limit,
            )
        case "validate" | "feedback":
            from wisp.evaluation.development import validate

            return validate(
                config,
                args.run,
                feedback=args.command == "feedback",
                split=args.split,
                source=args.source,
                limit=args.limit,
                cached=args.command == "feedback" and args.cached,
            )
        case "archive" | "compare":
            from wisp.evaluation.comparison import compare

            return compare(
                config,
                args.run,
                archive=args.command == "archive",
                ids=None if args.all else args.ids,
                budgets=args.budgets,
                compatible=args.compatible,
            )
        case "pairs":
            from wisp.evaluation.pairs import paired

            return paired(config.assets, args.table, args.seed, args.repetitions)
        case _:
            raise ValueError(f"Unknown operation {args.command!r}.")


def main() -> None:
    """Configure execution before importing numerical libraries."""

    interface = parser()
    args = interface.parse_args()
    try:
        config = Config.load(args.config)
        if args.vq is not None:
            config = replace(config, vq=args.vq)
        if args.transform is not None:
            config = replace(config, transform=args.transform)
        device = args.device
        if args.command in {"check", "pairs", "archive", "rate"}:
            device = "cpu"
        os.environ["WISP_DEVICE"] = device
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = str(config.threads)
        import torch

        from wisp.device import describe_device

        torch.set_num_threads(config.threads)
        print(describe_device(), file=sys.stderr, flush=True)
        print(dispatch(config, args))
    except (OSError, ValueError, KeyError) as error:
        interface.error(str(error))
