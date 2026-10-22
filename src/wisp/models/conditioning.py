from __future__ import annotations

import torch
from torch import Tensor, nn


def activate(x: Tensor) -> Tensor:
    """Apply the sigmoid-gated activation used by the conditioning network."""

    return x * torch.sigmoid(x)


def group_norm(in_channels: int) -> nn.GroupNorm:
    """Construct channel-group normalization with the pretrained epsilon."""

    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-06, affine=True)


class Downsample(nn.Module):
    """Strided convolution with asymmetric bottom and right padding."""

    def __init__(self, in_channels: int) -> None:
        """Define the spatial reduction kernel with explicit external padding."""

        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        """Pad exactly one row and column before reducing resolution."""

        pad = (0, 1, 0, 1)
        x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)

        return x


class ResnetBlock(nn.Module):
    """Normalized convolutional residual with an optional shortcut projection."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int | None = None,
        conv_shortcut: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Match channel transitions and shortcut names in the conditioning checkpoint."""

        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut
        self.norm1 = group_norm(in_channels)
        self.conv1 = torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = group_norm(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, stride=1, padding=1
                )
            else:
                self.nin_shortcut = torch.nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=1, padding=0
                )

    def forward(self, x: Tensor) -> Tensor:
        """Combine the two activated convolutions with the projected input."""

        h = x
        h = self.norm1(h)
        h = activate(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = activate(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock(nn.Module):
    """Spatial attention over the entire feature map or a set of local windows."""

    def __init__(self, in_channels: int, patch_size: int = 16) -> None:
        """Set up normalized query, key, value and output projections."""

        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.norm = group_norm(in_channels)
        self.q = torch.nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = torch.nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = torch.nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = torch.nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x: Tensor) -> Tensor:
        """Use global attention on small maps and crop replicated padding on larger maps."""

        h_ = self.norm(x)
        Q = self.q(h_)
        K = self.k(h_)
        V = self.v(h_)
        d = self.patch_size
        b, c, H, W = Q.shape
        if H <= d and W <= d:
            q = Q.reshape(b, c, H * W).permute(0, 2, 1)
            k = K.reshape(b, c, H * W)
            w_ = torch.bmm(q, k) * int(c) ** (-0.5)
            w_ = torch.nn.functional.softmax(w_, dim=2).permute(0, 2, 1)
            h_ = torch.bmm(V.reshape(b, c, H * W), w_).reshape(b, c, H, W)

            return x + self.proj_out(h_)
        pad_h = (d - H % d) % d
        pad_w = (d - W % d) % d
        if pad_h > 0 or pad_w > 0:
            Q = torch.nn.functional.pad(Q, (0, pad_w, 0, pad_h), mode="replicate")
            K = torch.nn.functional.pad(K, (0, pad_w, 0, pad_h), mode="replicate")
            V = torch.nn.functional.pad(V, (0, pad_w, 0, pad_h), mode="replicate")
        _, _, H_pad, W_pad = Q.shape
        num_patches_h, num_patches_w = (H_pad // d, W_pad // d)
        num_patches = num_patches_h * num_patches_w
        Q = Q.reshape(b, c, num_patches_h, d, num_patches_w, d).permute(0, 2, 4, 1, 3, 5)
        K = K.reshape(b, c, num_patches_h, d, num_patches_w, d).permute(0, 2, 4, 1, 3, 5)
        V = V.reshape(b, c, num_patches_h, d, num_patches_w, d).permute(0, 2, 4, 1, 3, 5)
        Q = Q.reshape(b * num_patches, c, d * d)
        K = K.reshape(b * num_patches, c, d * d)
        V = V.reshape(b * num_patches, c, d * d)
        q = Q.permute(0, 2, 1)
        w_ = torch.bmm(q, K)
        w_ = w_ * int(c) ** (-0.5)
        w_ = torch.nn.functional.softmax(w_, dim=2)
        w_ = w_.permute(0, 2, 1)
        h_ = torch.bmm(V, w_)
        h_ = h_.reshape(b, num_patches_h, num_patches_w, c, d, d).permute(0, 3, 1, 4, 2, 5)
        h_ = h_.reshape(b, c, H_pad, W_pad)
        if pad_h > 0 or pad_w > 0:
            h_ = h_[:, :, :H, :W]
        h_ = self.proj_out(h_)

        return x + h_


class Encoder(nn.Module):
    """Convolutional source transform producing one vector per coding site."""

    def __init__(self, ch: int, z_ch: int, ds: int, up2x: bool, light: bool = False) -> None:
        """Assemble the stride-dependent feature pyramid and attention layers."""

        super().__init__()
        self.conv_in = nn.Conv2d(3, ch, kernel_size=3, stride=2 if up2x else 1, padding=1)
        self.down_block_0 = nn.Sequential(
            ResnetBlock(in_channels=ch, out_channels=ch),
            ResnetBlock(in_channels=ch, out_channels=ch),
            Downsample(ch),
        )
        self.down_block_1 = nn.Sequential(
            ResnetBlock(in_channels=ch, out_channels=ch),
            ResnetBlock(in_channels=ch, out_channels=ch),
            Downsample(ch) if ds >= 8 else nn.Identity(),
        )
        self.down_block_2 = nn.Sequential(
            ResnetBlock(in_channels=ch, out_channels=ch * 2),
            ResnetBlock(in_channels=ch * 2, out_channels=ch * 2),
            Downsample(ch * 2) if ds >= 16 else nn.Identity(),
        )
        self.down_block_3 = nn.Sequential(
            ResnetBlock(in_channels=ch * 2, out_channels=ch * 2),
            ResnetBlock(in_channels=ch * 2, out_channels=ch * 2),
            Downsample(ch * 2) if ds >= 32 else nn.Identity(),
        )
        self.down_block_4 = nn.Sequential(
            ResnetBlock(in_channels=ch * 2, out_channels=ch * 4),
            AttnBlock(ch * 4, patch_size=32),
            ResnetBlock(in_channels=ch * 4, out_channels=ch * 4),
            AttnBlock(ch * 4, patch_size=32),
        )
        out_ch = ch * 4
        self.mid_block = nn.Sequential(
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
            AttnBlock(out_ch, patch_size=32),
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
        )
        self.norm_out = group_norm(out_ch)
        self.conv_out = nn.Conv2d(out_ch, z_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Reduce the input resolution and emit continuous codebook features."""

        h = self.conv_in(x)
        h = self.down_block_0(h)
        h = self.down_block_1(h)
        h = self.down_block_2(h)
        h = self.down_block_3(h)
        h = self.down_block_4(h)
        h = self.mid_block(h)
        h = self.norm_out(h)
        h = activate(h)
        h = self.conv_out(h)

        return h


class Decoder(nn.Module):
    """Lightweight conditioning decoder used by both synthesis paths."""

    def __init__(self, out_ch: int, z_ch: int, ds: int, up2x: bool, light: bool = False) -> None:
        """Build the compatible attention stack for the fixed effective stride."""

        super().__init__()
        self.conv_in = nn.Conv2d(z_ch, out_ch, kernel_size=3, stride=1, padding=1)
        if ds not in (16, 32) or not light:
            raise ValueError("Expected the CoD-Lite stride-16 architecture.")
        self.block = nn.Sequential(
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
            AttnBlock(out_ch, patch_size=32),
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
            AttnBlock(out_ch, patch_size=32),
            ResnetBlock(in_channels=out_ch, out_channels=out_ch),
        )
        self.norm_out = group_norm(out_ch)
        self.conv_out = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.ada = nn.Identity()

    def forward(self, z: Tensor) -> Tensor:
        """Convert codebook vectors into spatial backbone conditioning features."""

        features = self.block(self.conv_in(z))

        return self.conv_out(activate(self.norm_out(features)))


class Codebook(nn.Module):
    """Embedding container retaining the original checkpoint key for hard indices."""

    def __init__(self, size: int) -> None:
        """Allocate one 128-channel vector for each possible token."""

        super().__init__()
        self.embedding = nn.Embedding(size, 128)


class Conditioning(nn.Module):
    """Analysis, embedding and conditioning layers shared by the codec."""

    def __init__(self, width: int, bits: int, stride: int, upsample: bool, light: bool) -> None:
        """Check the effective stride and create the three pretrained submodules."""

        super().__init__()
        if bits != 8 or (stride, upsample) not in ((16, True), (32, False)) or not light:
            raise ValueError("Unsupported conditioning architecture.")
        self.encoder = Encoder(128, 128, stride, upsample, light=light)
        self.bottleneck = Codebook(1 << bits)
        self.decoder = Decoder(width, 128, stride, upsample, light=light)
