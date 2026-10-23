from __future__ import annotations

import json
import random
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.config import Config, Training
from wisp.device import DEVICE
from wisp.image import gradient, magnitude
from wisp.io import digest, rows, staged, write_json, write_rows
from wisp.models.joint import JointModel
from wisp.models.store import Models

from .contours import fit_contours, rebuild_cache
from .data import Dataset, Job
from .objective import structure_loss, visual

type Record = dict[str, int | float | str]


def fingerprint(config: Config, data: Dataset) -> dict[str, str]:
    """Bind resumable state to source code, model files and the snapshot of the training split."""

    package = Path(__file__).resolve().parents[1]
    files = {str(p.relative_to(package)): digest(p) for p in sorted(package.rglob("*.py"))}
    for path in sorted((config.assets / "models").iterdir()):
        if path.is_file():
            files[f"models/{path.name}"] = digest(path)
    files["split"] = digest(data.root / "split.csv")
    for name, _ in data.split():
        for file in (f"images/{name}.png", f"poses/{name}.json"):
            files[file] = digest(data.root / file)
    if data.extra is not None:
        files["extra"] = digest(data.extra / "manifest.json")

    return files


def additional_loss(prediction: Tensor, target: Tensor, settings: Training) -> Tensor:
    """Measure excess and missing edge magnitude relative to a three-pixel neighborhood."""

    produced, observed = (magnitude(gradient(image)) for image in (prediction, target))
    extra = (produced - F.max_pool2d(observed, 3, 1, 1)).relu()
    missing = (observed - F.max_pool2d(produced, 3, 1, 1)).relu()

    return settings.extra_fake * extra.mean() + settings.extra_miss * missing.mean()


class Trainer:
    """Own the optimizer, random stream, sample order and progress of a joint training run."""

    def __init__(
        self, models: Models, data: Dataset, settings: Training, *, from_release: bool
    ) -> None:
        """Initialize all frozen dependencies in the same order as the original training process."""

        self.settings = settings
        self.data = data
        self.tasks = data.jobs(settings.all_rates)
        self.rng = random.Random(settings.seed)
        _ = models.backbone, models.judge
        torch.manual_seed(settings.seed)
        self.model = JointModel(models).to(DEVICE)
        if from_release:
            self.model.load_state_dict(
                torch.load(models.root / "joint.pt", map_location="cpu", weights_only=True)
            )
        params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        self.initial = {name: p.detach().clone() for name, p in params.items()}
        if set(settings.rates) != {name.partition(".")[0] for name in params}:
            raise ValueError("Optimizer groups must cover every trainable parameter exactly once.")
        self.groups = {
            key: {n: p for n, p in params.items() if n.partition(".")[0] == key}
            for key in settings.rates
        }
        self.optimizer = torch.optim.AdamW(
            [
                {"params": list(group.values()), "lr": settings.rates[key] * settings.lr_scale}
                for key, group in self.groups.items()
            ],
            weight_decay=0.004,
        )
        self.total = settings.epochs * len(self.tasks)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, self.total, eta_min=0.000018 * settings.lr_scale
        )
        self.log: list[Record] = []

    def update(self, job: Job, epoch: int, index: int) -> None:
        """Backpropagate one rate-matched crop and clip gradients independently in each group."""

        key, budget = job
        whole = epoch == self.settings.epochs - 1 and index in (3, 31) and budget != 1680
        frame, target, geometry, grid = self.data.crop(job, epoch, whole, self.rng)
        resolution = 16 if index % 6 == 5 else 8
        prediction, ids, candidates, scores, rho, _, people = self.model(
            frame, target, geometry, grid, resolution
        )
        dist = structure_loss(prediction, target, people * self.settings.people)
        if self.settings.extra_fake or self.settings.extra_miss:
            dist = dist + additional_loss(prediction, target, self.settings)
        content = visual(self.model.models, prediction, target)
        moves = scores.softmax(-1)[:, :, 1:].sum(-1).mean()
        loss = dist * 9 + 0.29 * content + 0.012 * moves + 0.023 * torch.mean((rho - 1).square())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norms = {
            name: float(nn.utils.clip_grad_norm_(group.values(), 0.29, error_if_nonfinite=True))
            for name, group in self.groups.items()
        }
        self.optimizer.step()
        self.scheduler.step()
        self.log.append(
            dict(
                id=key,
                budget=budget,
                epoch=epoch,
                step=len(self.log),
                people=len(geometry) // 5,
                whole=int(whole),
                u=resolution,
                loss=loss.item(),
                struct=dist.item(),
                visual=content.item(),
                edits=int((ids != candidates[:, :, 0]).sum()),
                **norms,
            )
        )

    def statistics(self) -> list[Record]:
        """Summarize parameter motion and pre-clipping RMS gradient by optimizer group."""

        return [
            {
                "module": key,
                "parameters": sum(p.numel() for p in group.values()),
                "rms_grad": float(np.mean([float(row[key]) ** 2 for row in self.log]) ** 0.5),
                "delta": sum(
                    (p.detach() - self.initial[n]).square().sum().item() for n, p in group.items()
                )
                ** 0.5,
            }
            for key, group in self.groups.items()
        ]

    def save(self, output: Path, versions: dict[str, str]) -> None:
        """Write a resumable checkpoint separately from the inference-only state dictionary."""

        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "py_rng": self.rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(DEVICE) if DEVICE.type == "cuda" else None,
            "options": asdict(self.settings),
            "versions": versions,
            "tasks": self.tasks,
            "log": self.log,
        }
        with staged(output / "last.pt") as path:
            torch.save(state, path)
        with staged(output / "models/joint.pt") as path:
            torch.save(self.model.state_dict(), path)
        write_rows(output / "training.csv", self.log)
        write_rows(output / "gradients.csv", self.statistics())

    def restore(self, checkpoint: Path, versions: dict[str, str]) -> None:
        """Restore the already-shuffled order and both random streams before another crop."""

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            state["versions"] != versions
            or sorted(state["tasks"]) != sorted(self.tasks)
            or state["options"] != asdict(self.settings)
        ):
            raise ValueError("Checkpoint inputs, training options or code changed.")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        if DEVICE.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], DEVICE)
        self.tasks = state["tasks"]
        self.log = state["log"]

    def train(self, output: Path, versions: dict[str, str], limit: int | None = None) -> None:
        """Advance to the cumulative step limit, checkpointing at fixed intervals and the last step."""

        stop = self.total if limit is None else min(limit, self.total)
        if stop < max(1, len(self.log)):
            raise ValueError("Invalid cumulative step limit.")
        if stop == len(self.log):
            self.save(output, versions)
        for step in range(len(self.log), stop):
            epoch, index = divmod(step, len(self.tasks))
            if index == 0:
                self.rng.shuffle(self.tasks)
            self.update(self.tasks[index], epoch, index)
            if (step + 1) % self.settings.checkpoint_interval == 0 or step + 1 == stop:
                self.save(output, versions)
                print(f"Step {step + 1}/{self.total}, loss {self.log[-1]['loss']}", flush=True)


def train(
    config: Config, run: str, mode: str, *, extra: Path | None = None, limit: int | None = None
) -> Path:
    """Run a clean replay, cache rebuild, fine-tuning pass or continuation in its own directory."""

    if mode not in {"resume", "replay", "rebuild", "tune"}:
        raise ValueError("Unknown training mode.")
    if extra is not None and mode != "tune" or limit is not None and mode not in {"tune", "resume"}:
        raise ValueError("Invalid training options for this mode.")
    output = config.run(run)
    models = Models(config)
    data = Dataset(config.assets / "data")
    replay = mode in {"replay", "rebuild"}
    settings = config.training
    if mode == "resume":
        if json.loads((output / "settings.json").read_text(encoding="utf-8"))["mode"] != "tune":
            raise ValueError("Resume requires a fine-tuning run.")
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        settings = Training(**state["options"])
        if (output / "extra").is_dir():
            data = Dataset(data.root, output / "extra")
        del state
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "models").mkdir()
        if extra is not None:
            data = data.extend(extra, output / "extra", Models(config))
        if replay:
            settings = replace(
                settings,
                epochs=2,
                lr_scale=1.0,
                people=1.0,
                extra_fake=0.0,
                extra_miss=0.0,
                all_rates=False,
            )
        else:
            shutil.copyfile(models.root / "contours.pt", output / "models/contours.pt")
    cache = data.root / "cache"
    if mode == "rebuild":
        cache = output / "cache"
        builder = Models(config)
        for job in data.split() + data.split(validation=True):
            rebuild_cache(data, builder, job, cache)
        del builder
    versions = fingerprint(config, data)
    if mode == "resume" and digest(output / "models/contours.pt") != versions["models/contours.pt"]:
        raise ValueError("The contour weights of this run have changed.")
    trainer = Trainer(models, data, settings, from_release=not replay)
    if mode == "resume":
        trainer.restore(output / "last.pt", versions)
    else:
        write_json(
            output / "settings.json",
            {"mode": mode, "settings": asdict(settings), "versions": versions},
        )
    trainer.train(output, versions, limit)
    if replay:
        fit_contours(data, cache, output, settings)
        compare_weights(config.assets, output)

    return output


def compare_weights(assets: Path, run: Path) -> None:
    """Compare each state tensor and log row with the released reference."""

    result: dict[str, object] = {}
    for name in ("joint", "contours"):

        def read(folder: Path, stem: str = name) -> dict[str, Tensor]:
            """Read one model state independently of the network definition."""

            return torch.load(
                folder / "models" / f"{stem}.pt", weights_only=True, map_location="cpu"
            )

        original, candidate = read(assets), read(run)
        if original.keys() != candidate.keys() or not all(
            torch.isfinite(t).all() for t in candidate.values()
        ):
            raise ValueError("Invalid replay state.")
        difference = [
            float((original[k].float() - t.float()).abs().max()) for k, t in candidate.items()
        ]
        result[name] = {
            "fields": len(original),
            "matching": sum(torch.equal(original[k], t) for k, t in candidate.items()),
            "max_abs": max(difference),
        }
    for stem in ("training", "gradients", "contours"):
        actual = rows(run / f"{stem}.csv")
        result[stem + "_log"] = {
            "steps": len(actual),
            "exact_rows": actual == rows(assets / "reference" / f"{stem}.csv"),
        }
    write_json(run / "replay.json", result)
