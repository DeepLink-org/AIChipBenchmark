"""FNONet standalone KernelSwift-style benchmark.

2D Fourier neural operator with lifting, retained spectral modes and pointwise residuals. The spectral kernel uses a low-rank factorization.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-24x32': {'shape': (24, 32), 'keep': 2}, 'grid-48x64': {'shape': (48, 64), 'keep': 3}}
DEFAULT_PROFILE = 'grid-24x32'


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
    shape, keep = profile["shape"], profile["keep"]
    channels = 8
    x = torch.randn(2, 4, *shape, generator=generator)
    lift = torch.randn(4 + len(shape), channels, generator=generator) * 0.18
    local = torch.randn(2, channels, channels, generator=generator) * 0.15
    mode_shape = (keep * 2,) * (len(shape) - 1) + (keep,)
    project = torch.randn(channels, 2, generator=generator) * 0.2
    rank = 4
    factors = [torch.randn(2, rank, channels, channels, dtype=torch.complex64, generator=generator) * 0.15]
    factors.append(torch.randn(2, rank, *mode_shape, dtype=torch.complex64, generator=generator) * 0.15)
    return [x, lift, local, project, *factors]


def spectral_layer(x, weight, keep):
    shape = x.shape[2:]
    dims = tuple(range(2, x.ndim))
    coeff = torch.fft.rfftn(x, dim=dims, norm="ortho")
    roi = []
    for axis, n in enumerate(shape):
        lo = torch.arange(keep, device=x.device)
        roi.append(lo if axis == len(shape) - 1 else torch.cat((lo, lo + n - keep)))
    region = (slice(None), slice(None), *torch.meshgrid(*roi, indexing="ij"))
    modes = coeff[region]
    out = torch.zeros_like(coeff)
    out[region] = torch.einsum("bi...,io...->bo...", modes, weight)
    return torch.fft.irfftn(out, s=shape, dim=dims, norm="ortho")


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, lift, local, project, *factors = inputs
        shape = x.shape[2:]
        coords = torch.meshgrid(*(torch.linspace(0, 1, n, device=x.device, dtype=x.dtype) for n in shape), indexing="ij")
        coords = torch.stack(coords)[None].expand(x.shape[0], -1, *shape)
        x = torch.einsum("bi...,io->bo...", torch.cat((x, coords), 1), lift)
        weights = torch.einsum("lrio,lr...->lio...", factors[0], factors[1])
        for weight, pointwise in zip(weights, local):
            filtered = spectral_layer(x, weight, self.profile["keep"])
            x = torch.nn.functional.gelu(filtered + torch.einsum("bi...,io->bo...", x, pointwise))
        return torch.einsum("bi...,io->bo...", x, project)
