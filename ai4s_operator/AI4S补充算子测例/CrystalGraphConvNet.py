"""CrystalGraphConvNet

Implementation: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/crystalgraphconvnet.py#L49
Profile source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/crystalgraphconvnet.py#L62
Ports the documented 45-atom and four-crystal CGCNN example and preserves the source gather, sigmoid/softplus message, sum, normalization and crystal pooling.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-45atoms': {'atoms': 45, 'neighbors': 12, 'atom_channels': 92, 'bond_channels': 41, 'hidden': 64, 'crystal_hidden': 128, 'blocks': 3}}
DEFAULT_PROFILE = 'official-45atoms'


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
    n, m = profile['atoms'], profile['neighbors']
    atom = torch.rand(n, profile['atom_channels'], generator=generator)
    bond = torch.rand(n, m, profile['bond_channels'], generator=generator)
    adjacency = torch.randint(n, (n, m), generator=generator)
    crystals = tuple(torch.randint(k, (k,), generator=generator) for k in (32, 8, 2, 3))
    return [atom, bond, adjacency, crystals]


class ConvLayer(nn.Module):
    def __init__(self, atoms, bonds):
        super().__init__()
        self.fc_full = nn.Linear(2 * atoms + bonds, 2 * atoms)
        self.bn1 = nn.BatchNorm1d(2 * atoms)
        self.bn2 = nn.BatchNorm1d(atoms)

    def forward(self, x, edge, neighbors):
        center = x[:, None, :].expand(*neighbors.shape, x.shape[-1])
        triplet = torch.cat((center, x[neighbors], edge), dim=-1)
        mapped = self.fc_full(triplet)
        gate, core = self.bn1(mapped.flatten(0, 1)).reshape_as(mapped).chunk(2, dim=-1)
        message = (gate.sigmoid() * torch.nn.functional.softplus(core)).sum(dim=1)
        return torch.nn.functional.softplus(x + self.bn2(message))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        c, hidden = self.profile['hidden'], self.profile['crystal_hidden']
        self.embedding = nn.Linear(self.profile['atom_channels'], c)
        self.convs = nn.ModuleList(ConvLayer(c, self.profile['bond_channels']) for _ in range(self.profile['blocks']))
        self.conv_to_fc = nn.Linear(c, hidden)
        self.fc_out = nn.Linear(hidden, 1)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        atoms, bonds, neighbors, crystals = inputs
        x = self.embedding(atoms)
        for conv in self.convs:
            x = conv(x, bonds, neighbors)
        x = torch.stack([x[indices].mean(dim=0) for indices in crystals], dim=0)
        return self.fc_out(torch.nn.functional.softplus(self.conv_to_fc(torch.nn.functional.softplus(x))))
