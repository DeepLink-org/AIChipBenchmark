"""
Multi_SymmetricConvNeXtBlock operator (PhysicsNeMo dlwp_healpix).

Multi-block stacked sequence of symmetric HEALPix spherical ConvNeXt residual
blocks with 12-face HEALPix spherical padding, equatorial symmetric 3x3 kernels,
and CappedGELU activations for global spherical atmospheric modeling (DLWP-HPX).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILES = {
    "hpx_stack_32": {
        "batch_size": 1,
        "in_channels": 24,
        "latent_channels": 64,
        "out_channels": 64,
        "height": 32,
        "width": 32,
        "num_blocks": 2,
        "upscale_factor": 2,
    },
    "hpx_stack_64": {
        "batch_size": 1,
        "in_channels": 24,
        "latent_channels": 96,
        "out_channels": 96,
        "height": 64,
        "width": 64,
        "num_blocks": 3,
        "upscale_factor": 2,
    },
}

DEFAULT_PROFILE = "hpx_stack_32"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [
        cfg["in_channels"],
        cfg["latent_channels"],
        cfg["out_channels"],
        cfg["num_blocks"],
        cfg["upscale_factor"],
    ]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn(
        cfg["batch_size"] * 12,
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        generator=gen,
        dtype=torch.float32,
    )
    return [x]


def _top_left_corner(top: torch.Tensor, left: torch.Tensor, p: int) -> torch.Tensor:
    ret = top.new_zeros((*top.shape[:-2], p, p))
    ret[..., -1, -1] = 0.5 * top[..., -1, 0] + 0.5 * left[..., 0, -1]
    for i in range(1, p):
        ret[..., -i - 1, -i:] = top[..., -i - 1, :i]
        ret[..., -i:, -i - 1] = left[..., :i, -i - 1]
        ret[..., -i - 1, -i - 1] = 0.5 * top[..., -i - 1, 0] + 0.5 * left[..., 0, -i - 1]
    return ret


def _bottom_right_corner(bottom: torch.Tensor, right: torch.Tensor, p: int) -> torch.Tensor:
    ret = bottom.new_zeros((*bottom.shape[:-2], p, p))
    ret[..., 0, 0] = 0.5 * bottom[..., 0, -1] + 0.5 * right[..., -1, 0]
    for i in range(1, p):
        ret[..., :i, i] = right[..., -i:, i]
        ret[..., i, :i] = bottom[..., i, -i:]
        ret[..., i, i] = 0.5 * bottom[..., i, -1] + 0.5 * right[..., -1, i]
    return ret


def _pad_north(c, t, tl, lft, bl, b, br, rgt, tr, p: int) -> torch.Tensor:
    d = (-2, -1)
    c = torch.cat((t.rot90(1, d)[..., -p:, :], c, b[..., :p, :]), dim=-2)
    left = torch.cat(
        (tl.rot90(2, d)[..., -p:, -p:], lft.rot90(-1, d)[..., -p:], bl[..., :p, -p:]),
        dim=-2,
    )
    right = torch.cat((tr[..., -p:, :p], rgt[..., :p], br[..., :p, :p]), dim=-2)
    return torch.cat((left, c, right), dim=-1)


def _pad_equator(c, t, tl, lft, bl, b, br, rgt, tr, p: int) -> torch.Tensor:
    c = torch.cat((t[..., -p:, :], c, b[..., :p, :]), dim=-2)
    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat((tr[..., -p:, :p], rgt[..., :p], br[..., :p, :p]), dim=-2)
    return torch.cat((left, c, right), dim=-1)


def _pad_south(c, t, tl, lft, bl, b, br, rgt, tr, p: int) -> torch.Tensor:
    d = (-2, -1)
    c = torch.cat((t[..., -p:, :], c, b.rot90(1, d)[..., :p, :]), dim=-2)
    left = torch.cat((tl[..., -p:, -p:], lft[..., -p:], bl[..., :p, -p:]), dim=-2)
    right = torch.cat(
        (tr[..., -p:, :p], rgt.rot90(-1, d)[..., :p], br.rot90(2, d)[..., :p, :p]),
        dim=-2,
    )
    return torch.cat((left, c, right), dim=-1)


def healpix_padding(x: torch.Tensor, padding: int) -> torch.Tensor:
    bf, ch, h, w = x.shape
    data = x.reshape(bf // 12, 12, ch, h, w)
    f = [torch.squeeze(face, dim=1) for face in torch.split(data, 1, dim=1)]

    p00 = _pad_north(f[0], f[1], f[2], f[3], f[3], f[4], f[8], f[5], f[1], padding)
    p01 = _pad_north(f[1], f[2], f[3], f[0], f[0], f[5], f[9], f[6], f[2], padding)
    p02 = _pad_north(f[2], f[3], f[0], f[1], f[1], f[6], f[10], f[7], f[3], padding)
    p03 = _pad_north(f[3], f[0], f[1], f[2], f[2], f[7], f[11], f[4], f[0], padding)

    p04 = _pad_equator(f[4], f[0], _top_left_corner(f[0], f[3], padding), f[3], f[7], f[11],
                       _bottom_right_corner(f[11], f[8], padding), f[8], f[5], padding)
    p05 = _pad_equator(f[5], f[1], _top_left_corner(f[1], f[0], padding), f[0], f[4], f[8],
                       _bottom_right_corner(f[8], f[9], padding), f[9], f[6], padding)
    p06 = _pad_equator(f[6], f[2], _top_left_corner(f[2], f[1], padding), f[1], f[5], f[9],
                       _bottom_right_corner(f[9], f[10], padding), f[10], f[7], padding)
    p07 = _pad_equator(f[7], f[3], _top_left_corner(f[3], f[2], padding), f[2], f[6], f[10],
                       _bottom_right_corner(f[10], f[11], padding), f[11], f[4], padding)

    p08 = _pad_south(f[8], f[5], f[0], f[4], f[11], f[11], f[10], f[9], f[9], padding)
    p09 = _pad_south(f[9], f[6], f[1], f[5], f[8], f[8], f[11], f[10], f[10], padding)
    p10 = _pad_south(f[10], f[7], f[2], f[6], f[9], f[9], f[8], f[11], f[11], padding)
    p11 = _pad_south(f[11], f[4], f[3], f[7], f[10], f[10], f[9], f[8], f[8], padding)

    padded = torch.stack((p00, p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11), dim=1)
    return padded.reshape(bf, ch, h + 2 * padding, w + 2 * padding)


class _SingleSymBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        latent_channels: int,
        out_channels: int,
        upscale_factor: int = 2,
        cap_value: float = 10.0,
    ) -> None:
        super().__init__()
        hidden = int(latent_channels * upscale_factor)
        self.register_buffer("cap", torch.tensor(cap_value, dtype=torch.float32))
        self.conv0 = nn.Conv2d(in_channels, hidden, kernel_size=3, padding=0)
        self.conv1 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(hidden, out_channels, kernel_size=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def _sym_conv(self, x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        x_pad = healpix_padding(x, padding=1)
        w_sym = 0.5 * (conv.weight + conv.weight.flip(-2, -1))
        return F.conv2d(x_pad, w_sym, conv.bias, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cap = self.cap.to(device=x.device, dtype=x.dtype)
        y = torch.minimum(F.gelu(self._sym_conv(x, self.conv0)), cap)
        y = torch.minimum(F.gelu(self._sym_conv(y, self.conv1)), cap)
        y = self.conv2(y)
        return self.skip(x) + y


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        latent_channels: int = 64,
        out_channels: int = 64,
        num_blocks: int = 2,
        upscale_factor: int = 2,
    ) -> None:
        super().__init__()
        blocks = []
        for idx in range(int(num_blocks)):
            c_in = in_channels if idx == 0 else latent_channels
            c_out = out_channels if idx == int(num_blocks) - 1 else latent_channels
            blocks.append(_SingleSymBlock(c_in, latent_channels, c_out, upscale_factor))
        self.blocks = nn.ModuleList(blocks)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h.contiguous()
