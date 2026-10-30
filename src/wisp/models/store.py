from __future__ import annotations

from copy import deepcopy
from functools import cached_property
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.coding.sampling import DensityPredictor
from wisp.config import Config
from wisp.device import DEVICE
from wisp.io import digest
from wisp.types import Projection

from .adapters import projection_weights
from .backbone import Backbone
from .calibration import Corrector
from .contours import Contours
from .entropy import Checkerboard
from .joint import JointModel
from .perceptual import Perceptual
from .refinement import Prior, Reliability

BASE_SHA = "af74235d4ec4485c425bb6de93354d0a3abfc6f060cac350c2a7ea3dbd65e0ca"
DETECTOR_SHA = "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"


def load_weights[M: nn.Module](
    module: M,
    path: Path,
    *,
    legacy_digest: str | None = None,
) -> M:
    """Load checkpoint tensors onto the CPU and strictly validate model parameters."""

    legacy = legacy_digest is not None and not is_zipfile(path)
    if legacy and digest(path) != legacy_digest:
        raise ValueError(f"Unverified legacy checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=not legacy)
    module.load_state_dict(state, strict=True)

    return module.eval().requires_grad_(False).to(DEVICE)


class Models:
    """Load weights lazily per workspace. Frozen networks stay outside adapter state dictionaries."""

    def __init__(self, config: Config, run: str | None = None) -> None:
        """Select the released pair or a completed candidate pair without copying shared weights."""

        self.config = config
        self.root = config.assets / "models"
        self.active = config.run(run) / "models" if run else self.root
        self._projections: dict[tuple[int, int], Projection] = {}
        self._renderers: dict[float, Prior] = {}

    @cached_property
    def backbone(self) -> Backbone:
        """Load the CoD-Lite checkpoint on meta tensors before folding timestep constants."""

        path = self.root / "backbone.pt"
        options = yaml.safe_load((self.root / "backbone.yaml").read_text())["model"]["net"][
            "init_args"
        ]
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        with torch.device("meta"):
            model = Backbone(**options)
        model.load_state_dict(
            {key.removeprefix("net."): v for key, v in state.items()}, strict=True, assign=True
        )
        model.requires_grad_(False)
        model.to(DEVICE)
        model.cache_condition()

        return model.eval().to(memory_format=torch.channels_last)

    @cached_property
    def detector(self) -> nn.Module:
        """Use the original keypoint resolution and filtering thresholds on the sender."""

        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        path = self.root / "detector.pth"
        detector = keypointrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=490,
            max_size=768,
            box_score_thresh=0.5,
            box_detections_per_img=24,
        )

        return load_weights(detector, path, legacy_digest=DETECTOR_SHA)

    @cached_property
    def prior(self) -> Prior:
        """Load the shared initialization and confidence network."""

        return load_weights(Prior(self), self.root / "prior.pt")

    @cached_property
    def rate(self) -> DensityPredictor:
        """Provide the pretrained sampler used by the joint model initializer."""

        return load_weights(DensityPredictor(), self.root / "density.pt")

    @cached_property
    def joint(self) -> JointModel:
        """Load the active packet-conditioned adapters."""

        return load_weights(JointModel(self), self.active / "joint.pt")

    @cached_property
    def entropy(self) -> Checkerboard | None:
        """Load the integer model only for runs that include an entropy checkpoint."""

        path = self.active / "entropy.pt"

        return Checkerboard.load(path) if path.is_file() else None

    @cached_property
    def terrain(self) -> Contours:
        """Load the four-bit contour predictor for the active run."""

        return load_weights(
            Contours().to(memory_format=torch.channels_last), self.active / "contours.pt"
        )

    @cached_property
    def guard(self) -> Reliability:
        """Load the local confidence and refinement heads."""

        return load_weights(
            Reliability().to(memory_format=torch.channels_last), self.root / "guard.pt"
        )

    @cached_property
    def corrector(self) -> Corrector:
        """Load the two-bit correction network shared by sparse and compatible packets."""

        return load_weights(
            Corrector().to(memory_format=torch.channels_last), self.root / "correction.pt"
        )

    @cached_property
    def judge(self) -> Perceptual:
        """Load sender perceptual features separately from evaluation weights."""

        return Perceptual(self.root / "alex_features.npz").to(DEVICE)

    @cached_property
    def atoms(self) -> Tensor:
        """Return the original luminance basis in checkpoint order."""

        return torch.from_numpy(np.load(self.root / "shapes.npy", allow_pickle=False)).to(DEVICE)

    @cached_property
    def residuals(self) -> Tensor:
        """Recreate the 4096 signed residual patterns in the transmitted index order."""

        color = torch.from_numpy(np.load(self.root / "residual.npy", allow_pickle=False)).to(DEVICE)
        gray = torch.cat([self.atoms, self.atoms.new_zeros((len(self.atoms), 72))], dim=1)
        basis = torch.cat([color, gray, color[:1024]])
        basis[3072:, :36] *= 0.08

        return F.normalize(basis)

    def distances(self, x: Tensor) -> Tensor:
        """Compute squared distances to the original embeddings before adapter offsets."""

        table = self.backbone.y_embedder.bottleneck.embedding.weight

        return x.square().sum(-1, keepdim=True) + table.square().sum(-1) - 2 * x @ table.T

    def projection(self, resolution: int, offset: int) -> Projection:
        """Cache the fixed projection for each training or inference subsampling phase."""

        key = resolution, offset
        if key not in self._projections:
            self._projections[key] = projection_weights(self.backbone, *key)

        return self._projections[key]

    def renderer(self, alpha: float) -> Prior:
        """Scale only the five legacy synthesis tensors, sharing the frozen backbone."""

        if alpha not in self._renderers:
            model = deepcopy(self.prior, {id(self): self})
            model.scale_synthesis(alpha)
            self._renderers[alpha] = model

        return self._renderers[alpha]
