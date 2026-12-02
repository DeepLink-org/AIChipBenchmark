"""CrystalGraphConvNet standalone KernelSwift-style benchmark.

Crystal material property prediction via gated neighbor/bond convolutions and crystal-wise pooling.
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
    atoms = torch.randn(4, n, 8, generator=generator)
    bonds = torch.randn(4, n, 6, 4, generator=generator)
    neighbor = (torch.arange(n)[:, None] + torch.arange(1, 7)) % n
    return [atoms, bonds, neighbor]


def aggregate(values, destination, node_count):
    return values.new_zeros(node_count, values.shape[-1]).index_add(0, destination, values)


def mlp(in_channels, out_channels):
    return nn.Sequential(nn.Linear(in_channels, 16), nn.SiLU(), nn.Linear(16, out_channels))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.convs = nn.ModuleList(nn.Linear(20, 16) for _ in range(3))
            self.readout = mlp(8, 1)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        atoms, bonds, neighbor = inputs
        for block in self.convs:
            other = atoms[:, neighbor]
            features = torch.cat((atoms[:, :, None, :].expand_as(other), other, bonds), -1)
            gate, value = block(features).chunk(2, -1)
            atoms = torch.nn.functional.softplus(atoms + (gate.sigmoid() * torch.nn.functional.softplus(value)).sum(2))
        return self.readout(atoms.mean(1))
