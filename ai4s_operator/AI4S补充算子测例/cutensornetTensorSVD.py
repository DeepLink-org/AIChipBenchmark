"""cutensornetTensorSVD

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/decomposition/tensor_svd_example.py
Uses the official rank-four input extents and the official grouping im|jn. Preserves the sample rank cap and absolute/relative cutoffs.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-16x16x16x16': {'shape': (16, 16, 16, 16)}}
DEFAULT_PROFILE = 'official-16x16x16x16'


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
    return [torch.rand(profile['shape'], generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        matrix = x.permute(0, 2, 1, 3).reshape(256, 256)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        threshold = torch.maximum(s[0] * 0.04, s.new_tensor(0.01))
        rank = min(128, int((s >= threshold).sum()))
        return u[:, :rank].reshape(16, 16, rank).permute(0, 2, 1), s[:rank], vh[:rank].reshape(rank, 16, 16).permute(2, 0, 1)
