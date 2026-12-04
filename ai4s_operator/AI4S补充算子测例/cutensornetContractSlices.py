"""cutensornetContractSlices

Implementation: https://docs.nvidia.com/cuda/cuquantum/26.06.0/cutensornet/api/functions.html#cutensornetcontractslices
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/network_contraction/tensornet_example_mpi.py
Uses the same mode layout and extents as the official MPI sample; sums the contributions of all slices of a common internal index.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-dim8': {'extent': 8, 'inputs': 4, 'ranks': (6, 6, 6, 6)}}
DEFAULT_PROFILE = 'official-dim8'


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
    return [torch.rand((profile['extent'],) * rank, dtype=torch.float64, generator=generator) for rank in profile['ranks']]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, d = inputs
        out = a.new_zeros((c.size(-1), d.size(0)))
        for i in range(c.size(0)):
            out = out + torch.einsum('abcdef,bgheij,agfik,lchdj->kl', a, b, c[i], d[..., i])
        return out
