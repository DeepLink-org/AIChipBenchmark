"""cutensornetGateSplit

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/samples/cutensornet/approxTN/gate_split_example.cu
Contracts the two documented four-mode tensors with the two-site gate, then splits the result into the official output mode order with a bond cap of sixteen.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-bond16': {'bond': 16, 'physical': 2, 'abs_cutoff': 0.01, 'rel_cutoff': 0.01}}
DEFAULT_PROFILE = 'official-bond16'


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
    n, d = profile['bond'], profile['physical']
    return [torch.rand(n, n, n, d, generator=generator), torch.rand(n, d, n, n, generator=generator),
            torch.rand(d, d, d, d, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, b, gate = inputs
        value = torch.einsum('ijkl,kopq,mnlo->ijmnpq', a, b, gate)
        sizes = value.shape
        matrix = value.reshape(sizes[0] * sizes[1] * sizes[2], -1)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        threshold = torch.maximum(s[0] * self.profile['rel_cutoff'], s.new_tensor(self.profile['abs_cutoff']))
        rank = min(self.profile['bond'], int((s >= threshold).sum()))
        return (u[:, :rank].reshape(*sizes[:3], rank).permute(0, 1, 3, 2), s[:rank],
                vh[:rank].reshape(rank, *sizes[3:]))
