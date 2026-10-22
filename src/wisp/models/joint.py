from __future__ import annotations

import copy
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.coding.people import person_fields
from wisp.coding.sampling import (
    context,
    control_shape,
    feature_shape,
    inputs,
    preprocess,
    transport,
)
from wisp.image import (
    assemble_pixels,
    blur_tensor,
    channels_last,
    dense,
    gradient,
    interpolate,
    luminance,
    magnitude,
    pool_to,
    round_rgb,
    straight_through,
    warp,
)
from wisp.models.adapters import Adapters
from wisp.types import Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


class JointModel(Adapters):
    """Trainable nonuniform sampler, code selector and packet-conditioned renderer."""

    def __init__(self, models: Models) -> None:
        """Initialize the shared adapters, sampler and pose gates in release order."""

        super().__init__(models)
        self.load_state_dict(models.prior.state_dict(), strict=False)
        self.scale_synthesis(0.83)
        self.scale.requires_grad_(False)
        self.sampler = copy.deepcopy(models.rate).requires_grad_(True)
        self.mass = nn.Parameter(torch.tensor([0.156, 0.97, 0.69]))
        self.pose = nn.Sequential(
            nn.Conv2d(5, 24, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(24, 32, 1),
        )
        self.gates = nn.ModuleList([nn.Conv2d(32, 768, 1) for _ in range(2)])
        self.mod = nn.Conv2d(32, 128, 1)
        self.score = dense(5 + 6, 24, 6)
        self.pixels = nn.Linear(32, 32)
        for layer in [*self.gates, self.mod, self.pixels]:
            z = cast(nn.Linear | nn.Conv2d, layer)
            nn.init.normal_(z.weight, std=0.007)
            nn.init.zeros_(cast(Tensor, z.bias))

    def labels(self, reference: Tensor, people: Tensor) -> Tensor:
        """Combine learned sampling scores and weak contours into four hard levels."""

        size = (reference.size(-2), reference.size(-1))
        shape = feature_shape(size)
        brightness = luminance(reference)
        prediction = self.sampler(inputs(reference, people, shape))
        edges = gradient(reference)
        coherent = magnitude(blur_tensor(edges, 7)) / (blur_tensor(magnitude(edges), 7) + 0.003)
        detail = torch.log1p(
            pool_to(
                0.65 * abs(brightness - blur_tensor(brightness, 7))
                + 0.55 * coherent * magnitude(edges),
                shape,
            )
            * 55
        )

        def center(x: Tensor) -> Tensor:
            """Standardize a score field with a floor on the standard deviation."""

            return (x - x.mean()) / x.std().clamp(min=0.19)

        controls = pool_to(0.68 * center(prediction) + 0.32 * center(detail), control_shape(size))
        controls = (1.5 + 1.04 * controls).clamp(0, 3)

        return straight_through(controls, controls.round())

    def density(self, labels: Tensor, people: Tensor) -> Tensor:
        """Reconstruct a positive unit-mean density from control labels and pose maps."""

        control = (
            F.interpolate(
                labels, (people.size(-2), people.size(-1)), mode="bicubic", align_corners=False
            )
            - 1.5
        )
        strength, head_weight, torso_weight = self.mass
        mass = (
            torch.exp(strength * control)
            + head_weight * blur_tensor(blur_tensor(people[:, :1], 5), 5)
            + torso_weight * blur_tensor(blur_tensor(people[:, 1:], 7), 7)
        )
        bounded = (mass / mass.mean()).clamp(0.6, 2.8)

        return bounded / bounded.mean()

    def logits(self, features: Tensor, conditions: Tensor) -> tuple[Tensor, Tensor]:
        """Rank six nearest embeddings using distance and local scene features."""

        table = self.models.backbone.y_embedder.bottleneck.embedding.weight
        score, ids = self.decisions(features, table, None)
        prior = self.models.distances(features).gather(-1, ids)
        raw = score + prior / 6
        relative = (prior - prior[:, :, :1]) / 24
        adjustment = self.score(torch.cat([conditions[0].permute(1, 2, 0), relative], 2))

        return (
            -prior / 6 + 0.77 * (raw - raw[:, :, :1]).clamp(-0.54, 0.54) + 0.43 * adjustment.tanh(),
            ids,
        )

    def table(self) -> Tensor:
        """Apply the trainable offset to the frozen synthesis dictionary."""

        return self.models.backbone.y_embedder.bottleneck.embedding.weight + self.book

    def quantize(
        self, features: Tensor, conditions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Select hard indices while retaining gradients for ranking and sampling."""

        logits, choices = self.logits(features, conditions)
        choice = logits.argmax(-1)
        selection = straight_through((logits / 1.15).softmax(-1), F.one_hot(choice, 6).float())
        embeddings = (self.table()[choices] * selection[:, :, :, None]).sum(-2)
        embeddings = embeddings + 0.16 * (features - features.detach())

        return (embeddings, choices.gather(-1, choice[..., None])[..., 0], choices, logits)

    def synthesize(self, embeddings: Tensor, conditions: Tensor, resolution: int = 16) -> Tensor:
        """Render the grid with pose conditioning at the input, two blocks and pixel head."""

        backbone = self.models.backbone
        rows, columns = embeddings.shape[:2]
        body = self.pose(conditions)
        code = channels_last(embeddings.permute(2, 0, 1)[None] + 0.12 * self.mod(body))
        condition = backbone.y_embedder.decoder(code)
        state = backbone.s_embedder.proj2(channels_last(F.pad(condition, (0, 0, 0, 0, 128, 0))))
        for j, block in enumerate(backbone.blocks):
            state = block(state, None)
            if j in (7, 17):
                gate_index = int(j == 17)
                adapter = self.a17 if gate_index else self.a7
                rms = state.detach().square().mean().sqrt() + 1e-06
                gain, bias = self.gates[gate_index](body).chunk(2, 1)
                state = (
                    state
                    + 0.1 * rms * adapter(state / rms)
                    + 0.043 * (state * gain.tanh() + bias.tanh() * rms)
                )
        input_weight, input_bias, state_weight, state_bias, projection, bias = (
            self.models.projection(resolution, 0 if resolution == 16 else 1)
        )
        pixel_inputs = F.linear(
            condition[0].permute(1, 2, 0).reshape(-1, 384), input_weight, input_bias
        ).view(-1, resolution * resolution, 32)
        context_features = F.linear(
            state[0].permute(1, 2, 0).reshape(-1, 384), state_weight, state_bias
        ).view(-1, resolution * resolution, 32)
        pixel_state = backbone.dec_net.input_proj(F.linear(pixel_inputs, projection) + bias)
        for block in backbone.dec_net.res_blocks:
            pixel_state = block(pixel_state, context_features)
        hidden = backbone.final_layer.norm(pixel_state)
        cue = self.pixels(body[0].permute(1, 2, 0).reshape(-1, 32))[:, None, :]
        output = backbone.final_layer.linear(hidden + 0.22 * self.head(hidden) + 0.05 * cue)

        return round_rgb(0.5 + 0.5 * assemble_pixels(output, rows, columns, resolution))

    def project(
        self, embeddings: Tensor, conditions: Tensor, forward: Tensor, resolution: int = 16
    ) -> Tensor:
        """Undo the sampling deformation and downsample to the displayed image size."""

        rendered = self.synthesize(embeddings, conditions, resolution)
        size = (forward.size(-2), forward.size(-1))
        scale = 3 if resolution == 16 else 2
        oversampled = warp(rendered, forward, (size[0] * scale, size[1] * scale))

        return interpolate(oversampled, size)

    def forward(
        self, frame: Tensor, reference: Tensor, geometry: bytes, grid: Shape, resolution: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run the joint training path and expose the discrete choices and density for loss terms."""

        people = person_fields((reference.size(-2), reference.size(-1)), geometry)
        labels = self.labels(reference, people)
        density = self.density(labels, people)
        forward, back = transport(density)
        rows, columns = (grid[1], grid[0])
        conditions = context(people, density, back, (rows, columns))
        features = preprocess(self.models, frame, back, (rows * 16, columns * 16))
        embeddings, selected, choices, scores = self.quantize(features, conditions)
        prediction = self.project(embeddings, conditions, forward, resolution)

        return (prediction, selected, choices, scores, density, labels, people)
