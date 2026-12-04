"""NavierStokes

Implementation: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/equation/pde/navier_stokes.py
Profile source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/test/equation/test_navier_stokes.py#L89
Uses the official PaddleScience PDE unit-test shape and two-layer MLP. Evaluates the residual using independent Torch differentiation of the predicted fields.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-2d-steady': {'dims': 2, 'time': False, 'points': 13, 'hidden': 16, 'layers': 2, 'nu': 0.1, 'rho': 1.0}, 'official-3d-steady': {'dims': 3, 'time': False, 'points': 13, 'hidden': 16, 'layers': 2, 'nu': 0.1, 'rho': 1.0}, 'official-2d-unsteady': {'dims': 2, 'time': True, 'points': 13, 'hidden': 16, 'layers': 2, 'nu': 0.1, 'rho': 1.0}, 'official-3d-unsteady': {'dims': 3, 'time': True, 'points': 13, 'hidden': 16, 'layers': 2, 'nu': 0.1, 'rho': 1.0}}
DEFAULT_PROFILE = 'official-2d-steady'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    return [torch.randn(profile['points'], profile['dims'] + int(profile['time']), generator=generator)]


def differentiate(value, coordinates):
    return torch.autograd.grad(value.sum(), coordinates, create_graph=True)[0]


def diagonal_second(first, coordinates, dims):
    return sum(differentiate(first[:, axis], coordinates)[:, axis:axis + 1] for axis in dims)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        d, t = self.profile['dims'], int(self.profile['time'])
        n, h = self.profile['layers'], self.profile['hidden']
        out = d + 1 if True else 1
        self.mlp = nn.Sequential(nn.Linear(d + t, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, out))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, = inputs
        with torch.enable_grad():
            coords = points if points.requires_grad else points.detach().requires_grad_(True)
            velocity_pressure = self.mlp(coords)
            dimension, time = self.profile['dims'], self.profile['time']
            axes = range(int(time), dimension + int(time))
            velocity = velocity_pressure[:, :dimension]
            grad_u = [differentiate(velocity[:, j], coords) for j in range(dimension)]
            grad_p = differentiate(velocity_pressure[:, -1], coords)
            continuity = sum(derivative[:, axis:axis + 1] for derivative, axis in zip(grad_u, axes))
            momentum = []
            for derivative, axis in zip(grad_u, axes):
                convection = (velocity * derivative[:, axes]).sum(dim=-1, keepdim=True)
                pressure = grad_p[:, axis:axis + 1] / self.profile['rho']
                viscosity = self.profile['nu'] * diagonal_second(derivative, coords, axes)
                transient = derivative[:, :1] if time else 0
                momentum.append(transient + convection + pressure - viscosity)
            return (continuity, *momentum)
