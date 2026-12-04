"""cutensornetNetworkComputeGradientsBackward

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/network_contraction/tensornet_example_gradients.py
Contracts the official six-node tensor network on the same indices and evaluates the reverse contractions for the first three arguments.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-dim36': {'extent': 36, 'ranks': (4, 4, 3, 4, 4, 3), 'gradient_inputs': (0, 1, 2)}}
DEFAULT_PROFILE = 'official-dim36'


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
    n = profile['extent']
    tensors = [torch.rand((n,) * rank, generator=generator, dtype=torch.float64) for rank in profile['ranks']]
    return [*tensors, torch.rand(n, n, generator=generator, dtype=torch.float64)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, c, d, e, f, cotangent = inputs
        n = a.size(0)
        a2, b2, c2 = a.reshape(n, -1), b.reshape(-1, n), c.reshape(n, -1)
        tail = d.reshape(n*n, n*n) @ (e.reshape(n*n, n*n) @ f.reshape(n*n, n))
        ab = a2 @ b2
        abc = ab @ c2
        gradient_c = ab.mT @ (cotangent @ tail.mT)
        gradient_ab = cotangent @ (c2 @ tail).mT
        gradient_a = gradient_ab @ b2.mT
        gradient_b = a2.mT @ gradient_ab
        return abc @ tail, gradient_a.reshape_as(a), gradient_b.reshape_as(b), gradient_c.reshape_as(c)
