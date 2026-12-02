"""ProteinFoldingSolver standalone KernelSwift-style benchmark.

Discrete folding objective on synthetic lattice-walk candidates. Computes nonbonded contacts, overlap penalties, and the low-energy CVaR under a supplied distribution.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'walk-8': {'length': 8, 'walks': 64}, 'walk-16': {'length': 16, 'walks': 256}}
DEFAULT_PROFILE = 'walk-8'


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
    n, b = profile["length"], profile["walks"]
    directions = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    turns = torch.randint(len(directions), (b, n - 1), generator=generator)
    positions = torch.cat((torch.zeros(b, 1, 3, dtype=torch.long), directions[turns].cumsum(1)), 1)
    return [positions, torch.rand(n, n, generator=generator), torch.randn(b, generator=generator).softmax(0)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        positions, contact_strength, probabilities = inputs
        dist = (positions[:, :, None] - positions[:, None, :]).abs().sum(-1)
        nonbonded = torch.ones_like(contact_strength, dtype=torch.bool).triu(2)
        energy = (dist.eq(0) & nonbonded).sum((-2, -1)) * 5 - ((dist.eq(1) & nonbonded) * contact_strength).sum((-2, -1))
        values, order = energy.sort()
        probability = probabilities[order]
        cumulative = probability.cumsum(0)
        alpha = 0.25
        weight = torch.minimum(probability, (alpha - (cumulative-probability)).clamp_min(0))
        return (weight * values).sum() / alpha, values[0], positions.index_select(0, order[:1])
