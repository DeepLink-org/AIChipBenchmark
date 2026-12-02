"""NavierStokes standalone KernelSwift-style benchmark.

Fixed-density 3-D incompressible Navier–Stokes residual with a manufactured velocity and pressure field.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'points-128': {'count': 128, 'nu': 0.017}, 'points-1024': {'count': 1024, 'nu': 0.009}}
DEFAULT_PROFILE = 'points-128'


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
    return [torch.rand(profile["count"], 4, generator=generator, dtype=torch.float64)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coords, = inputs
        t, x, y, z = coords.unbind(dim=-1)
        decay = torch.exp(-t)
        u = decay * x.sin() * z.cos()
        v = decay * x.cos() * y.sin()
        w = decay * y.sin() * z.sin()
        velocity = torch.stack((u, v, w), dim=-1)
        zero = torch.zeros_like(t)
        du = torch.stack((decay * x.cos() * z.cos(), zero, -decay * x.sin() * z.sin()), dim=-1)
        dv = torch.stack((-decay * x.sin() * y.sin(), decay * x.cos() * y.cos(), zero), dim=-1)
        dw = torch.stack((zero, decay * y.cos() * z.sin(), decay * y.sin() * z.cos()), dim=-1)
        gradient = torch.stack((du, dv, dw), dim=-2)
        convection = (gradient * velocity[:, None, :]).sum(dim=-1)
        pressure_gradient = (x + y + z).cos()[:, None]
        momentum = -velocity + convection + pressure_gradient + 2 * self.profile["nu"] * velocity
        return gradient.diagonal(dim1=-2, dim2=-1).sum(-1), momentum
