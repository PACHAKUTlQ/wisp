from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .conditioning import Conditioning


class RMSNorm(nn.Module):
    """Root mean square normalization used by the final CoD pixel projection."""

    def __init__(self, hidden_size: int, eps: float = 1e-06) -> None:
        """Allocate a per-channel gain and retain the checkpoint variance epsilon."""

        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Normalize the last dimension in single precision before restoring the input dtype."""

        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        return self.weight * hidden_states.to(input_dtype)


class NerfEmbedder(nn.Module):
    """Positional features used when extracting the cached subpixel projection."""

    def __init__(self, in_channels: int, hidden_size_input: int, max_freqs: int) -> None:
        """Define the joint pixel feature and cosine basis projection."""

        super().__init__()
        self.max_freqs = max_freqs
        self.hidden_size_input = hidden_size_input
        self.embedder = nn.Sequential(
            nn.Linear(in_channels + max_freqs**2, hidden_size_input, bias=True)
        )

    def fetch_pos(self, patch_size: int, device_str: str, dtype_str: str) -> Tensor:
        """Form the separable frequency basis at each position inside one patch."""

        device = torch.device(device_str)
        dtype = getattr(torch, dtype_str.removeprefix("torch."))
        pos_x = torch.linspace(0, 1, patch_size, device=device, dtype=dtype)
        pos_y = torch.linspace(0, 1, patch_size, device=device, dtype=dtype)
        pos_y, pos_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
        pos_x = pos_x.reshape(-1, 1, 1)
        pos_y = pos_y.reshape(-1, 1, 1)
        freqs = torch.linspace(0, self.max_freqs, self.max_freqs, dtype=dtype, device=device)
        freqs_x = freqs[None, :, None]
        freqs_y = freqs[None, None, :]
        coeffs = (1 + freqs_x * freqs_y) ** (-1)
        dct_x = torch.cos(pos_x * freqs_x * torch.pi)
        dct_y = torch.cos(pos_y * freqs_y * torch.pi)
        dct = (dct_x * dct_y * coeffs).view(1, -1, self.max_freqs**2)

        return dct


class NerfFinalLayer(nn.Module):
    """Output normalization and RGB projection for the pretrained pixel network."""

    def __init__(self, hidden_size: int, out_channels: int) -> None:
        """Match the original normalization and output weight shapes."""

        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=1e-06)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """Project normalized hidden features to output channels."""

        x = self.norm(x)
        x = self.linear(x)

        return x


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply the supplied channel shift and scale across spatial positions."""

    if len(x.shape) == 4:
        b, c = x.shape[:2]

        return x * (1 + scale.view(b, c, 1, 1)) + shift.view(b, c, 1, 1)
    else:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class LayerNorm2d(nn.LayerNorm):
    """Channel normalization with a channels-first tensor interface."""

    def __init__(self, num_channels: int, eps: float = 1e-06, affine: bool = True) -> None:
        """Configure layer normalization for one spatial feature vector."""

        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Temporarily move channels to the last axis for normalization."""

        x = input
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)

        return x


class BottleneckPatchEmbed(nn.Module):
    """Checkpoint-compatible patch projections for the fixed zero-noise input."""

    def __init__(
        self,
        patch_size: int = 16,
        in_chans: int = 3,
        pca_dim: int = 768,
        embed_dim: int = 768,
        bias: bool = True,
    ) -> None:
        """Preserve both projection tensors for strict pretrained weight loading."""

        super().__init__()
        self.proj1 = nn.Conv2d(
            in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.proj2 = nn.Conv2d(pca_dim + embed_dim, embed_dim, kernel_size=1, stride=1, bias=bias)


class TimestepEmbedder(nn.Module):
    """Sinusoidal conditioning network evaluated once at the frozen timestep."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        """Allocate the frequency projection and nonlinear embedding layers."""

        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000) -> Tensor:
        """Compute sine and cosine pairs for a batch of scalar timesteps."""

        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

        return embedding

    def forward(self, t: Tensor) -> Tensor:
        """Project the timestep basis into the backbone channel space."""

        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)

        return t_emb


class ResBlock(nn.Module):
    """Conditional pixel residual with independently modulated hidden channels."""

    def __init__(self, channels: int) -> None:
        """Build the normalized residual branch and its three conditioning projections."""

        super().__init__()
        self.channels = channels
        self.in_ln = nn.LayerNorm(channels, eps=1e-06)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Apply the per-pixel shift, gain and residual gate."""

        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = self.in_ln(x) * (1 + scale_mlp) + shift_mlp
        h = self.mlp(h)

        return x + gate_mlp * h


class SimpleMLPAdaLN(nn.Module):
    """Container for the pretrained subpixel conditioning and residual weights."""

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        z_channels: int,
        num_res_blocks: int,
        patch_size: int,
    ) -> None:
        """Preserve projection dimensions and the order of adaptive residual blocks."""

        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.patch_size = patch_size
        self.cond_embed = nn.Linear(z_channels, patch_size**2 * model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        res_blocks = []
        for _i in range(num_res_blocks):
            res_blocks.append(ResBlock(model_channels))
        self.res_blocks = nn.ModuleList(res_blocks)


class DiCoBlock(nn.Module):
    """Spatial mixing, channel attention and feedforward weights for a single CoD block."""

    def __init__(self, hidden_size: int, mlp_ratio: float = 4.0) -> None:
        """Register all original weights before folding the fixed timestep projection."""

        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.conv2 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=3,
            padding=1,
            stride=1,
            groups=hidden_size,
            bias=True,
        )
        self.conv3 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=1,
                padding=0,
                stride=1,
                groups=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )
        ffn_channel = int(mlp_ratio * hidden_size)
        self.conv4 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=ffn_channel,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.conv5 = nn.Conv2d(
            in_channels=ffn_channel,
            out_channels=hidden_size,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.norm1 = LayerNorm2d(hidden_size, affine=False, eps=1e-06)
        self.norm2 = LayerNorm2d(hidden_size, affine=False, eps=1e-06)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )


class CacheDiCoBlock(nn.Module):
    """Inference block with the six timestep-dependent vectors evaluated in advance."""

    def __init__(self, block: DiCoBlock, condition: Tensor) -> None:
        """Replace the learned timestep projection with its constant output."""

        super().__init__()
        self.block = block
        (
            self.shift_msa,
            self.scale_msa,
            self.gate_msa,
            self.shift_mlp,
            self.scale_mlp,
            self.gate_mlp,
        ) = self.block.adaLN_modulation(condition).chunk(6, dim=-1)
        del self.block.adaLN_modulation

    def forward(self, inp: Tensor, c: None) -> Tensor:
        """Mix spatial and channel features using the cached modulation vectors."""

        x = self.block.norm1(inp)
        x = modulate(x, self.shift_msa, self.scale_msa)
        x = F.gelu(self.block.conv2(self.block.conv1(x)))
        x = x * self.block.ca(x)
        x = self.block.conv3(x)
        x = inp + self.gate_msa.unsqueeze(-1).unsqueeze(-1) * x
        x = x + self.gate_mlp.unsqueeze(-1).unsqueeze(-1) * self.block.conv5(
            F.gelu(self.block.conv4(modulate(self.block.norm2(x), self.shift_mlp, self.scale_mlp)))
        )

        return x


class Backbone(nn.Module):
    """Frozen CoD-Lite layers referenced by the analysis and synthesis paths."""

    def __init__(
        self,
        *,
        hidden_size: int,
        ds: int = 32,
        codebook_bits: int,
        up2x: bool = False,
        light: bool,
        patch_size: int = 16,
        hidden_size_x: int = 32,
        in_channels: int = 3,
        bottleneck_dim: int = 128,
        mlp_ratio: float = 4.0,
        num_blocks: int = 31,
        num_cond_blocks: int = 28,
        **metadata: object,
    ) -> None:
        """Build the checkpoint topology and validate the joint model projection widths."""

        super().__init__()
        if (hidden_size, hidden_size_x, patch_size, bottleneck_dim, in_channels) != (
            384,
            32,
            16,
            128,
            3,
        ):
            raise ValueError("Incompatible CoD pixel projection.")
        self.y_embedder = Conditioning(hidden_size, codebook_bits, ds, up2x, light)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder_x = nn.Conv2d(hidden_size, hidden_size_x * patch_size**2, 1)
        self.x_embedder = NerfEmbedder(in_channels + hidden_size_x, hidden_size_x, max_freqs=8)
        self.s_embedder = BottleneckPatchEmbed(patch_size, in_channels, bottleneck_dim, hidden_size)
        self.blocks = nn.ModuleList(
            DiCoBlock(hidden_size, mlp_ratio=mlp_ratio) for _ in range(num_cond_blocks)
        )
        self.dec_net = SimpleMLPAdaLN(
            hidden_size_x,
            hidden_size_x,
            in_channels,
            hidden_size,
            num_blocks - num_cond_blocks,
            patch_size,
        )
        self.final_layer = NerfFinalLayer(hidden_size_x, in_channels)

    @torch.no_grad()
    def cache_condition(self) -> None:
        """Fold zero-timestep modulation after assigning the pretrained tensors."""

        device = next(self.t_embedder.parameters()).device
        condition = self.t_embedder(torch.zeros(1, device=device))
        self.blocks = nn.ModuleList(
            CacheDiCoBlock(cast(DiCoBlock, block), condition) for block in self.blocks
        )
