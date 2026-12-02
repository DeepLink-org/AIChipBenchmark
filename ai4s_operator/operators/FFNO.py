"""FFNO standalone KernelSwift-style benchmark.

Factorized Fourier operator with a separate one-axis spectral kernel per physical axis and a pointwise residual.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-24': {'grid': 24}, 'grid-64': {'grid': 64}}
DEFAULT_PROFILE = 'grid-24'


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
    n = profile["grid"]
    x = torch.randn(2, 8, n, n, generator=generator)
    w = torch.randn(3, 2, 8, 8, 6, dtype=torch.complex64, generator=generator) * 0.1
    return [x, w]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, weight = inputs
        for layer in weight:
            parts = []
            for axis, w in zip((-2, -1), layer):
                row = x.movedim(axis, -1)
                spec = torch.fft.rfft(row, norm="ortho")
                out = torch.zeros_like(spec)
                out[..., :w.shape[-1]] = torch.einsum("bi...k,iok->bo...k", spec[..., :w.shape[-1]], w)
                parts.append(torch.fft.irfft(out, n=row.shape[-1], norm="ortho").movedim(-1, axis))
            x = x + torch.nn.functional.gelu(parts[0] + parts[1])
        return x
