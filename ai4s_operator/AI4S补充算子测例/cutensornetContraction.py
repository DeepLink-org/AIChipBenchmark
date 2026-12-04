"""cutensornetContraction

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/network_contraction/tensornet_example.py
Contracts the official four rank-six tensors on the documented modes, with extent eight for every mode.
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
        return torch.einsum('abcdef,bgheij,magfik,lchdjm->kl', *inputs)
