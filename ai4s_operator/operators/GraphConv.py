"""GraphConv standalone KernelSwift-style benchmark.

MoFlow relation-wise graph convolution with learned bond-specific messages and a self-node update.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'atoms-16': {'atoms': 16}, 'atoms-64': {'atoms': 64}}
DEFAULT_PROFILE = 'atoms-16'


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
    n = profile["atoms"]
    features = torch.randn(4, n, 8, generator=generator)
    relation = torch.randint(5, (4, n, n), generator=generator)
    adjacency = torch.stack([relation == k for k in range(4)], dim=1).float()
    weights = torch.randn(4, 8, 12, generator=generator) * 0.25
    return [features, adjacency, weights, torch.randn(8, 12, generator=generator) * 0.25]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, adjacency, weights, self_weight = inputs
        message = torch.einsum("bni,rio->brno", nodes, weights)
        return (adjacency @ message).sum(1) + nodes @ self_weight
