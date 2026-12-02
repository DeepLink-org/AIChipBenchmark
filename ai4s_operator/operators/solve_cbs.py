"""solve_cbs standalone KernelSwift-style benchmark.

2D periodic Convergent Born Series Helmholtz reference for several source-frequency pairs in a heterogeneous velocity field.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-32': {'side': 32, 'steps': 24}, 'grid-72': {'side': 72, 'steps': 36}}
DEFAULT_PROFILE = 'grid-32'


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
    n = profile["side"]
    grid = torch.linspace(-1, 1, n)
    medium = 1.5 + 0.2 * (-(grid[:, None]**2 + grid[None, :]**2) * 6).exp()
    source = torch.zeros(3, n, n)
    source[torch.arange(3), [n//4, n//2, 3*n//4], n//4] = 1
    return [medium, source, torch.tensor([0.6, 0.85, 1.2])]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        medium, source, omega = inputs
        wave_sq = (omega[:, None, None] / medium).square()
        k0 = (wave_sq.amax((-2,-1), keepdim=True) + wave_sq.amin((-2,-1), keepdim=True)) / 2
        contrast = wave_sq - k0
        epsilon = 0.15 + contrast.abs().amax((-2,-1), keepdim=True)
        frequency = (2 * torch.pi * torch.fft.fftfreq(medium.shape[-1], device=medium.device, dtype=medium.dtype)).square()
        propagator = (frequency[:, None] + frequency[None, :] - k0 - 1j * epsilon).reciprocal()
        potential = contrast - 1j * epsilon
        gamma = 1j * potential / epsilon
        rhs = source / medium.square()
        u = torch.zeros_like(potential)
        for _ in range(self.profile["steps"]):
            correction = torch.fft.ifft2(propagator * torch.fft.fft2(potential * u + rhs)) - u
            u = u + gamma * correction
        return u.real, u.imag
