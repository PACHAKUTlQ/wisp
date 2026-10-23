from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from wisp.device import DEVICE
from wisp.image import resize, tensor
from wisp.types import Detection, FloatArray, Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def centre(
    points: FloatArray, confidence: FloatArray, ix: list[int], fallback: list[float]
) -> FloatArray:
    """Average visible keypoints, falling back to the corresponding box landmark."""

    selected = np.array(ix)[confidence[ix] > 0.55]

    return points[selected].mean(0) if len(selected) else np.asarray(fallback)


def encode_people(people: Sequence[Detection], size: Shape, max_people: int) -> bytes:
    """Rank and deduplicate visible people before writing five bytes per record."""

    h, w = size
    keep = []
    for person in people:
        left, top, right, bottom = person["rect"]
        width = right - left
        height = bottom - top
        if person["prob"] < 0.69 or width * height < 38 or height < 6:
            continue
        points = np.asarray(person["points"])
        confidence = np.array(person["conf"])

        head = centre(
            points, confidence, [0, 1, 2, 3, 4], [(left + right) / 2, top + 0.18 * height]
        )
        hip = centre(points, confidence, [11, 12], [(left + right) / 2, top + 0.61 * height])
        xy = np.clip(np.rint([*head, *hip]), 0, [w - 1, h - 1] * 2).astype(int)
        code = bytes([*xy, int(np.clip(round(width), 3, 192))])
        score = (
            person["prob"]
            * (0.75 + 0.25 * np.clip(confidence.mean() / 5, 0, 1))
            * (1 + 0.28 * np.exp(-(((height - 23) / 23) ** 2)))
        )
        keep.append((float(score), code))
    selected = []
    for _, word in sorted(keep, reverse=True):
        if any((word[0] - t[0]) ** 2 + (word[1] - t[1]) ** 2 < 9 for t in selected):
            continue
        selected.append(word)
        if len(selected) == max_people:
            break

    return b"".join(selected)


def iter_people(buf: bytes) -> Iterator[tuple[int, int, int, int, int]]:
    """Yield head, hip and box width values in the transmitted order."""

    if len(buf) % 5:
        raise ValueError("person data length")
    for i in range(0, len(buf), 5):
        yield buf[i], buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]


def person_fields(hw: Shape, buf: bytes) -> Tensor:
    """Project the transmitted geometry into separate soft head and torso maps."""

    h, w = hw
    v, u = np.indices(hw, dtype="f")
    heads = np.zeros(hw, "f")
    torsos = heads.copy()
    for a, b, c, d, s in iter_people(buf):
        if max(a, c) >= w or max(b, d) >= h or (not s):
            raise ValueError("person data")
        r = np.clip(s * 0.19, 2.5, 9)
        heads = np.maximum(heads, np.exp(-((u - a) ** 2 + (v - b) ** 2) / (2 * r * r)))
        z = (((u - a) * (c - a) + (v - b) * (d - b)) / max(1, (c - a) ** 2 + (d - b) ** 2)).clip(
            0, 1.45
        )
        d2 = (u - a - z * (c - a)) ** 2 + (v - b - z * (d - b)) ** 2
        torsos = np.maximum(torsos, np.exp(-d2 / (2 * np.clip(0.39 * s, 4, 18) ** 2)))

    return torch.from_numpy(np.stack([heads, torsos]).astype("f")).to(DEVICE)[None]


def overlay(hw: Shape, buf: bytes, words: Sequence[Shape] = ()) -> Image.Image:
    """Draw head and hip geometry and observation centers on a transparent image."""

    im = Image.new("RGBA", hw[::-1])
    z = ImageDraw.Draw(im)
    for a, b, c, d, s in iter_people(buf):
        z.line((a, b, c, d), (33, 232, 227, 245), width=2)
        r = float(np.clip(s * 0.18, 2, 6))
        z.ellipse((a - r, b - r, a + r, b + r), outline="#ffcc44", width=1)
        z.rectangle((c - 1, d - 1, c + 1, d + 1), fill="#ffffff")
    for x, y in words:
        z.ellipse((x - 1, y - 1, x + 1, y + 1), fill="#fa5d52")

    return im


@torch.no_grad()
def locate(models: Models, im: Image.Image) -> list[Detection]:
    """Detect people on the sending side and map all coordinates to the displayed size."""

    frame = resize(im, 512)
    prediction = models.detector([tensor(frame)[0]])[0]
    out = {key: value.detach().cpu() for key, value in prediction.items()}
    sx, sy = [a / b for a, b in zip(resize(frame).size, frame.size, strict=True)]
    results: list[Detection] = []
    for box, s, k, c in zip(
        out["boxes"], out["scores"], out["keypoints"], out["keypoints_scores"], strict=True
    ):
        pts = np.array(k[:, :2]) * [sx, sy]
        results.append(
            Detection(
                rect=(np.array(box) * [sx, sy, sx, sy]).tolist(),
                prob=float(s),
                points=pts.tolist(),
                conf=c.tolist(),
            )
        )

    return results


def trusted(people: Sequence[Detection]) -> list[Detection]:
    """Filter source detections by confidence, area and visible height."""

    return [
        a
        for a in people
        if a["prob"] >= 0.68
        and a["rect"][3] - a["rect"][1] > 6
        and ((a["rect"][3] - a["rect"][1]) * (a["rect"][2] - a["rect"][0]) > 35)
    ]


def pose_cost(src: Detection, dst: Detection) -> float:
    """Measure box overlap and confidence-weighted agreement between visible joints."""

    a, b, x, y = src["rect"]
    w = x - a
    h = y - b
    A, B, X, Y = dst["rect"]
    scale = max(8, np.hypot(w, h))
    kp = np.asarray(src["points"])
    q = np.asarray(dst["points"])
    visible = np.clip((np.asarray(src["conf"]) - 0.4) / 3.5, 0, 1)
    conf = np.clip((np.asarray(dst["conf"]) - 0.4) / 3.5, 0, 1)
    ii = np.maximum(0, min(X, x) - max(A, a)) * np.maximum(0, min(Y, y) - max(B, b))
    iou = ii / (w * h + (X - A) * (Y - B) - ii + 0.01)
    affinity = np.exp(-((kp - q) ** 2).sum(1) / ((0.15 * scale) ** 2 + 1.5))
    sim = (affinity * (0.32 + 0.68 * conf) * visible).sum() / (visible.sum() + 0.03)

    return 1 - (0.36 * iou + 0.64 * sim) * dst["prob"] ** 0.65 if iou > 0.18 else 1.0


def discrepancy(source: Sequence[Detection], sensed: Sequence[Detection]) -> float:
    """Match source and recovered poses and penalize missed and spurious detections."""

    focus = trusted(source)
    if not focus:
        return 0.0
    if not sensed:
        return 1.0
    err = np.ones(len(focus))
    cost = np.array([[pose_cost(s, d) for d in sensed] for s in focus])
    a, b = linear_sum_assignment(cost)
    err[a] = cost[a, b]
    unmatched = sum((max(0, d["prob"] - 0.8) for i, d in enumerate(sensed) if i not in b))

    return 0.82 * err.mean() + 0.18 * err.max() + 0.08 * min(1, unmatched)


def compare_poses(
    models: Models, src: Sequence[Detection], img1: Image.Image, img2: Image.Image
) -> tuple[float, float]:
    """Score two local previews using the same detector as the original photograph."""

    if not trusted(src):
        return (0.0, 0.0)

    return (
        float(discrepancy(src, locate(models, img1))),
        float(discrepancy(src, locate(models, img2))),
    )
