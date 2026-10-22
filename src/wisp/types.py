from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

type Shape = tuple[int, int]
type Box = tuple[int, int, int, int]
type FloatArray = NDArray[np.float32] | NDArray[np.float64]
type ImageArray = NDArray[np.uint8]
type Gradients = tuple[FloatArray, FloatArray, FloatArray]
type Scores = dict[str, float | int]
type Baseline = tuple[Tensor, Tensor, bytes, bytes]
type Projection = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
type Statistics = tuple[int, int, float, float]


class Detection(TypedDict):
    """A source detector result scaled to the displayed image coordinates."""

    rect: list[float]
    prob: float
    points: list[list[float]]
    conf: list[float]


class Draft(NamedTuple):
    """Quantized scene, sender preview and diagnostics for one byte budget."""

    indices: Tensor
    preview: Tensor
    geometry: bytes
    controls: bytes
    changes: int
    passes: list[Statistics]
    min_jacobian: float


class Decoded(NamedTuple):
    """Decoded RGB and estimated local reconstruction error, both in display coordinates."""

    image: Image.Image
    risk: Image.Image
