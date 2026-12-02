"""ChipDeepONets standalone KernelSwift-style benchmark.

Deep operator query evaluation with separate sensor and coordinate encoders. Conditions on the heat source, boundary values and boundary type.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'sensors-32': {'sensors': 32}, 'sensors-128': {'sensors': 128}}
DEFAULT_PROFILE = 'sensors-32'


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
    n = profile["sensors"]
    batch = 4
    source = torch.randn(batch, n, generator=generator)
    points = torch.rand(batch, n, 2, generator=generator)
    boundary = torch.randn(batch, n, generator=generator)
    boundary_type = torch.nn.functional.one_hot(torch.arange(batch) % 4, 4).float()
    return [source, points, boundary, boundary_type]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        n = self.profile["sensors"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.source = nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, 24))
            self.trunk = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 24))
            self.bias = nn.Parameter(torch.zeros(()))
            self.boundary = nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, 24))
            self.boundary_type = nn.Sequential(nn.Linear(4, 24), nn.Tanh())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        source, points = inputs[:2]
        features = self.source(source)
        features = features * self.boundary(inputs[2]) * self.boundary_type(inputs[3])
        return torch.einsum("bf,bqf->bq", features, self.trunk(points)) + self.bias
