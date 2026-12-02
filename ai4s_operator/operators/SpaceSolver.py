"""SpaceSolver standalone KernelSwift-style benchmark.

Periodic Euler finite-volume restriction of the CFD spatial RHS with MUSCL reconstruction and Rusanov face flux.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'cells-128': {'cells': 128}, 'cells-1024': {'cells': 1024}}
DEFAULT_PROFILE = 'cells-128'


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
    n = profile["cells"]
    x = 2 * torch.pi * torch.arange(n) / n
    density, speed, pressure = 1 + 0.1 * x.sin(), 0.2 * x.cos(), 1 + 0.1 * x.cos()
    return [torch.stack((density, density * speed, pressure / 0.4 + 0.5 * density * speed.square()), -1)]


def euler_flux(state):
    density, momentum, energy = state.unbind(-1)
    velocity = momentum / density
    pressure = 0.4 * (energy - 0.5 * momentum * velocity)
    flux = torch.stack((momentum, momentum * velocity + pressure, velocity * (energy + pressure)), -1)
    return flux, velocity.abs() + (1.4 * pressure / density).sqrt()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        u, = inputs
        before, after = u - u.roll(1, 0), u.roll(-1, 0) - u
        slope = torch.where(before * after > 0, before.sign() * torch.minimum(before.abs(), after.abs()), 0)
        left, right = u + 0.5 * slope, (u - 0.5 * slope).roll(-1, 0)
        flux_l, speed_l = euler_flux(left)
        flux_r, speed_r = euler_flux(right)
        flux = (flux_l + flux_r - torch.maximum(speed_l, speed_r)[..., None] * (right-left)) / 2
        return (flux.roll(1, 0) - flux) * u.shape[0]
