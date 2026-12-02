"""AFNOBlock standalone KernelSwift-style benchmark.

AFNO block with layer normalization, adaptive spectral mixing and channel MLP residual.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-16': {'side': 16, 'channels': 8, 'fraction': 1.0}, 'grid-32': {'side': 32, 'channels': 16, 'fraction': 0.55}}
DEFAULT_PROFILE = 'grid-16'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError as error:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from error


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    side, c = profile["side"], profile["channels"]
    field = torch.randn((2, side, side, c), generator=generator)
    b = c // 2
    w1 = 0.18 * torch.randn((2, b, b), dtype=torch.complex64, generator=generator)
    w2 = 0.18 * torch.randn(w1.shape, dtype=w1.dtype, generator=generator)
    b1 = 0.05 * torch.randn((2, b), dtype=w1.dtype, generator=generator)
    b2 = 0.05 * torch.randn((2, b), dtype=w1.dtype, generator=generator)
    ffn_in = 0.15 * torch.randn((c, 2 * c), generator=generator)
    ffn_out = 0.15 * torch.randn((2 * c, c), generator=generator)
    return [field, w1, w2, b1, b2, ffn_in, ffn_out]


def adaptive_mix(x, w1, w2, bias1, bias2, keep, threshold, scale=1, shift=0):
    b, height, width, channels = x.shape
    blocks, block_size, _ = w1.shape
    spectrum = torch.fft.rfft2(x, dim=(1, 2), norm="ortho").reshape(b, height, width // 2 + 1, blocks, block_size)
    total = min(height, width) // 2 + 1
    band = slice(total - keep, total + keep)
    hidden = torch.einsum("bhwki,kio->bhwko", spectrum[:, band, :keep], w1) + bias1
    hidden = torch.complex((hidden.real * scale + shift).relu(), (hidden.imag * scale + shift).relu())
    mixed = torch.einsum("bhwki,kio->bhwko", hidden, w2) + bias2
    mixed = torch.view_as_complex(torch.nn.functional.softshrink(torch.view_as_real(mixed.resolve_conj()), threshold))
    out = torch.zeros_like(spectrum)
    out[:, band, :keep] = mixed
    field = torch.fft.irfft2(out.reshape(b, height, width // 2 + 1, channels), s=(height, width), dim=(1, 2), norm="ortho")
    return x + field


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, w1, w2, b1, b2, ffn_in, ffn_out = inputs
        c = x.shape[-1]
        normal = torch.nn.functional.layer_norm(x, (c,))
        modes = int((min(x.shape[1:3]) // 2 + 1) * self.profile["fraction"])
        x = x + adaptive_mix(normal, w1, w2, b1, b2, modes, 0.01)
        return x + torch.nn.functional.gelu(torch.nn.functional.layer_norm(x, (c,)) @ ffn_in) @ ffn_out
