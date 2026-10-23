from __future__ import annotations

import os

import torch


def resolve_device(name: str) -> torch.device:
    """Resolve and validate the execution device."""

    name = name.strip().lower()

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        device = torch.device(name)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid device: {name!r}") from error

    if device.type == "cpu":
        return torch.device("cpu")

    if device.type != "cuda":
        raise ValueError(f"Unsupported device: {name!r}")

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable with PyTorch {torch.__version__}.")

    index = device.index if device.index is not None else 0
    count = torch.cuda.device_count()

    if not 0 <= index < count:
        raise ValueError(f"Invalid CUDA device {index}. Visible devices: {count}.")

    torch.cuda.set_device(index)

    return torch.device("cuda", index)


DEVICE = resolve_device(os.environ.get("WISP_DEVICE", "auto"))


def describe_device() -> str:
    """Describe the active execution device."""

    if DEVICE.type == "cpu":
        return f"CPU | PyTorch {torch.__version__}"

    name = torch.cuda.get_device_name(DEVICE)
    free, total = torch.cuda.mem_get_info(DEVICE)

    return (
        f"{DEVICE} | {name} | "
        f"{free / 2**30:.2f}/{total / 2**30:.2f} GiB free | "
        f"PyTorch {torch.__version__} | CUDA {torch.version.cuda}"
    )
