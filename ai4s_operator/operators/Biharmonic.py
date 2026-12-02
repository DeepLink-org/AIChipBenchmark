"""Biharmonic standalone KernelSwift-style benchmark.

PaddleScience differential expression evaluated on a synthetic separable field with PyTorch autodiff.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'2d-256': {'points': 256, 'axes': 2, 'load_over_rigidity': 0.25}, '3d-4096': {'points': 4096, 'axes': 3, 'load_over_rigidity': 0.25}}
DEFAULT_PROFILE = '2d-256'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    size, axes = profile["points"], profile["axes"]
    return [torch.rand(size, axes, generator=generator), torch.arange(1, axes + 1, dtype=torch.float32)]


def gradient(value, points):
    return torch.autograd.grad(value, points, torch.ones_like(value), create_graph=True)[0]


def laplacian(value, points):
    first = gradient(value, points)
    return sum(gradient(first[:, index], points)[:, index] for index in range(points.shape[-1]))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coords, frequencies = inputs
        with torch.enable_grad():
            points = coords.detach().requires_grad_(True)
            field = torch.sin(points * frequencies).sum(-1)
            return laplacian(laplacian(field, points), points) - self.profile["load_over_rigidity"]
