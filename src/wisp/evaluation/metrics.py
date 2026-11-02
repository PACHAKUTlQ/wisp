from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import gaussian_filter as gf
from scipy.ndimage import maximum_filter

from wisp.coding.transform import low_energy
from wisp.types import Box, FloatArray, Gradients, Scores


def similarity_map(a: FloatArray, b: FloatArray) -> FloatArray:
    """Compute channel-wise SSIM before restricting the valid centers to a region."""

    def ga(t: FloatArray) -> FloatArray:
        """Apply the fixed eleven-pixel Gaussian window independently to each channel."""

        return gf(t, (1.5, 1.5, 0), radius=(5, 5, 0))

    x, y = (ga(a), ga(b))
    p = ga(a * b) - x * y

    return (
        (2 * x * y + 6.5025)
        * (2 * p + 58.5225)
        / ((x * x + y * y + 6.5025) * (ga(a * a) + ga(b * b) - x * x - y * y + 58.5225))
    )


def residual_metrics(original: Image.Image, decoded: Image.Image) -> Scores:
    """Measure full-range Y and mean Cb/Cr MSE and low-band RGB error in byte units."""

    error = np.asarray(original, dtype=np.float64) - np.asarray(decoded, dtype=np.float64)
    y = error @ np.array([0.299, 0.587, 0.114])
    cb = (error[..., 2] - y) / 1.772
    cr = (error[..., 0] - y) / 1.402
    energy = low_energy(error)

    return {
        "luma_mse": float(np.mean(y**2)),
        "chroma_mse": float(np.mean(cb**2 + cr**2) / 2),
        "lf_energy": energy,
        "lf_mse": energy / error.size,
    }


def metrics(original: Image.Image, decoded: Image.Image) -> Scores:
    """Compute full-frame distortion, structural similarity, detail and unsigned edge scores."""

    a = np.asarray(original, dtype="float64")
    b = np.asarray(decoded, dtype="float64")
    if a.shape != b.shape:
        raise ValueError("Image shapes differ.")

    ss = similarity_map(a, b)
    u, v = [z @ np.array([0.299, 0.587, 0.114]) for z in [a, b]]
    h, g = [z - gf(z, 1.2, radius=4) for z in (u, v)]

    def edge(z: FloatArray) -> NDArray[np.bool_]:
        """Threshold the spatial gradient magnitude of smoothed luminance."""

        dx, dy = np.gradient(gf(z, 0.85))

        return np.hypot(dx, dy) >= 18

    s, t = (edge(u), edge(v))
    pr = (t & maximum_filter(s, size=3)).sum() / max(1, t.sum())
    re = (s & maximum_filter(t, size=3)).sum() / max(1, s.sum())

    return {
        "psnr": -10 * np.log10(max(1e-12, np.square(a - b).mean() / 65025)),
        "ssim": float(ss[5:-5, 5:-5].mean()),
        "hf_corr": (h * g).sum() / max(1e-09, np.sqrt((h * h).sum() * (g * g).sum())),
        "hf_nrmse": np.sqrt(np.square(h - g).sum() / max(1e-09, (h * h).sum())),
        "edge_f1": 2 * pr * re / max(1e-12, pr + re),
        "precision": pr,
        "recall": re,
    }


def grad(img: Image.Image) -> Gradients:
    """Estimate vertical, horizontal and magnitude maps for signed contour matching."""

    y = np.asarray(img, dtype="f") @ np.array([0.299, 0.587, 0.114], "f")
    a, b = np.gradient(gf(y, 0.85))

    return (a, b, np.hypot(a, b))


def unmatched(query: Gradients, target: Gradients) -> NDArray[np.bool_]:
    """Mark edges lacking a neighbor within one pixel and 45 degrees of orientation."""

    a, b, m = query
    strong = m >= 18
    coordinates = np.nonzero(strong)
    i, j = coordinates
    last_row, last_column = np.array(m.shape) - 1
    vertical, horizontal, strength = (a[coordinates], b[coordinates], m[coordinates])
    c, d, n = target
    found = np.zeros(len(i), bool)
    for r in (-1, 0, 1):
        for t in (-1, 0, 1):
            idx = (np.clip(i + r, 0, last_row), np.clip(j + t, 0, last_column))
            found |= (n[idx] >= 18) & (
                vertical * c[idx] + horizontal * d[idx] >= 0.7071067811865476 * strength * n[idx]
            )
    strong[coordinates] = ~found

    return strong


def directional(
    original: Gradients,
    decoded: Gradients,
    extra: NDArray[np.bool_],
    miss: NDArray[np.bool_],
    box: Box,
) -> dict[str, float | str]:
    """Count signed edge matches and report extras and omissions per thousand pixels."""

    x, y, X, Y = box
    region = np.s_[y:Y, x:X]
    area = (X - x) * (Y - y)
    source_count = int((original[2][region] >= 18).sum())
    decoded_count = int((decoded[2][region] >= 18).sum())
    added = int(extra[region].sum())
    missed = int(miss[region].sum())
    precision = (decoded_count - added) / decoded_count if decoded_count else 0.0
    recall = (source_count - missed) / source_count if source_count else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        if source_count and decoded_count
        else ""
    )

    return {
        "added": 1000 * added / area,
        "missed": 1000 * missed / area,
        "combined": 1000 * (added + missed) / area,
        "dir_precision": precision if decoded_count else "",
        "dir_recall": recall if source_count else "",
        "dir_f1": f1,
    }


def per_pool(z: Scores) -> dict[str, float | int | str]:
    """Recover region scores from additive counts and sums without averaging ratios."""

    nr, nd = (z["ref_edges"], z["dec_edges"])
    p = (nd - z["added_edges"]) / nd if nd else 0.0
    r = (nr - z["missed_edges"]) / nr if nr else 0.0

    return {
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "f1_defined": int(bool(nr and nd)),
        "precision": p if nd else "",
        "recall": r if nr else "",
        "extra": 1000 * z["added_edges"] / z["pixels"],
        "miss": 1000 * z["missed_edges"] / z["pixels"],
        "hf": z["hf_product"] / max(1e-09, math.sqrt(z["hf_ref_sq"] * z["hf_dec_sq"])),
        "ssim": z["ssim_sum"] / z["ssim_samples"],
        "psnr": -10.0 * math.log10(max(1e-12, z["rgb_sse"] / (3 * z["pixels"] * 65025))),
    }


def measure(
    ref: Image.Image, im: Image.Image, box: Box, gi: Gradients
) -> dict[str, float | int | str]:
    """Filter full images before selecting valid window centers inside the evaluation box."""

    if im.size != ref.size:
        raise ValueError(f"Received dimensions differ from original {im.size} != {ref.size}")
    x, y, X, Y = box
    win = np.s_[y:Y, x:X]
    gd = grad(im)
    ex, mi = (unmatched(gd, gi), unmatched(gi, gd))
    nd = int((gd[2][win] >= 18).sum())
    nr = int((gi[2][win] >= 18).sum())
    a, b = [np.asarray(i, dtype="float64") for i in (ref, im)]

    ss = similarity_map(a, b)
    valid = ss[max(5, y) : min(ref.height - 5, Y), max(5, x) : min(ref.width - 5, X)]
    if not valid.size:
        raise ValueError(f"No valid SSIM centers at {box}")
    luma = np.array([0.299, 0.587, 0.114])
    h, g = [(z - gf(z, 1.2, radius=4))[win] for z in (a @ luma, b @ luma)]
    counts: Scores = {
        "pixels": (X - x) * (Y - y),
        "ref_edges": nr,
        "dec_edges": nd,
        "missed_edges": int(mi[win].sum()),
        "added_edges": int(ex[win].sum()),
        "ssim_samples": valid.size,
        "ssim_sum": float(valid.sum()),
        "hf_product": float((h * g).sum()),
        "hf_ref_sq": float((h * h).sum()),
        "hf_dec_sq": float((g * g).sum()),
        "rgb_sse": float(np.square(a[win] - b[win]).sum()),
    }

    return {**counts, **per_pool(counts)}
