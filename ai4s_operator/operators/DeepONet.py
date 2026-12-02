"""DeepONet standalone KernelSwift-style benchmark.

Deep operator query evaluation with separate sensor and coordinate encoders.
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
    return [source, points]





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

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        source, points = inputs[:2]
        features = self.source(source)
        return torch.einsum("bf,bqf->bq", features, self.trunk(points)) + self.bias
