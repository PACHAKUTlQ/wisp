from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wisp.image import adapter, assemble_pixels, channels_last, dense, interpolate, round_rgb
from wisp.models.backbone import Backbone
from wisp.types import Projection, Shape

if TYPE_CHECKING:
    from wisp.models.store import Models


def projection_weights(backbone: Backbone, resolution: int, offset: int) -> Projection:
    """Extract only the subpixel rows needed for the selected projection phase."""

    network = backbone
    channels = 32
    device = network.y_embedder_x.weight.device
    subpixels = torch.arange(offset, 16, 16 // resolution, device=device)
    indices = (16 * subpixels[:, None] + subpixels).flatten()
    input_weight = (
        network.y_embedder_x.weight.flatten(1)
        .reshape(channels, 256, -1)[:, indices]
        .permute(1, 0, 2)
        .reshape(-1, 384)
    )
    if network.y_embedder_x.bias is None:
        raise ValueError("Missing projection bias.")
    input_bias = network.y_embedder_x.bias.reshape(channels, 256)[:, indices].T.flatten()
    state_weight = network.dec_net.cond_embed.weight.view(256, channels, 384)[indices].reshape(
        -1, 384
    )
    state_bias = network.dec_net.cond_embed.bias.view(256, channels)[indices].flatten()
    embedding = cast(nn.Linear, network.x_embedder.embedder[0])
    projection = embedding.weight[:, 3 : 3 + channels]
    phase = network.x_embedder.fetch_pos(16, str(device), "float32")[0, indices]
    bias = F.linear(phase, embedding.weight[:, 3 + channels :], embedding.bias)

    return (input_weight, input_bias, state_weight, state_bias, projection, bias)


class Adapters(nn.Module):
    """Shared codebook offsets and synthesis corrections with stable checkpoint names."""

    def __init__(self, models: Models) -> None:
        """Create trainable offsets while leaving the frozen backbone outside this module."""

        super().__init__()
        self.models = models
        self.quant = dense(128 + 128 + 6, 36, 6)
        self.send = nn.Parameter(torch.zeros(256, 128))
        self.book = nn.Parameter(torch.zeros(256, 128))
        self.a7 = adapter(384, 8)
        self.a17 = adapter(384, 8)
        self.head = dense(32, 16, 32)
        self.scale = nn.Parameter(torch.zeros(1))

    def decisions(
        self, features: Tensor, base: Tensor, src: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Score the nearest six embeddings with learned distance and residual features."""

        distances, neighbors = self.models.distances(features).topk(6, largest=False)
        raw = base[neighbors]
        nearest = raw[:, :, 0]
        inputs = torch.cat(
            [features / 1.6, (features - nearest) / 0.65, (distances - distances[..., :1]) / 32],
            dim=-1,
        )
        adjustment = self.quant(inputs)
        metric = ((features[:, :, None, :] - raw - self.send[neighbors]) ** 2).sum(-1)
        score = -metric / 6.0 + 0.8 * adjustment

        return (score, neighbors)

    def synth(
        self, embeddings: Tensor, size: Shape, resolution: int = 16, offset: int = 0
    ) -> Tensor:
        """Render embeddings through the two residual adapters and the shared pixel head."""

        backbone = self.models.backbone
        rows, columns = embeddings.shape[:2]
        condition = backbone.y_embedder.decoder(channels_last(embeddings.permute(2, 0, 1)[None]))
        inp = F.pad(condition, (0, 0, 0, 0, 128, 0))
        state = backbone.s_embedder.proj2(channels_last(inp))
        for j, block in enumerate(backbone.blocks):
            state = block(state, None)
            if j in (7, 17):
                adapter = self.a7 if j == 7 else self.a17
                state = (
                    state
                    + 0.1
                    * adapter(state / (state.detach().square().mean().sqrt() + 1e-06))
                    * state.detach().square().mean().sqrt()
                )
        input_weight, input_bias, state_weight, state_bias, projection, bias = (
            self.models.projection(resolution, offset)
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
        delta = 0.22 * self.head(hidden)
        output = backbone.final_layer.linear(hidden + delta)
        view = 0.5 + 0.5 * assemble_pixels(output, rows, columns, resolution)
        view = round_rgb(view)
        pred = interpolate(view, size)

        return pred

    def receive(self, indices: Tensor, size: Shape, resolution: int = 16) -> Tensor:
        """Look up compatible grid indices and render them at display resolution."""

        table = self.models.backbone.y_embedder.bottleneck.embedding.weight + self.book

        return self.synth(table[indices.long()], size, resolution)

    def scale_synthesis(self, factor: float) -> None:
        """Rescale only the residual projection tensors common to both synthesis paths."""

        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if name in {"a7.2.weight", "a17.2.weight", "book", "head.2.weight", "head.2.bias"}:
                    parameter.mul_(factor)
