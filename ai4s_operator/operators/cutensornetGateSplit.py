"""cutensornetGateSplit standalone KernelSwift-style benchmark.

Contract two MPS tensors, apply a fixed two-qubit gate, then split by SVD.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'bond-4': {'bond': 4}, 'bond-16': {'bond': 16}}
DEFAULT_PROFILE = 'bond-4'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["bond"]
    left = torch.randn(n, 2, n, generator=generator)
    right = torch.randn(n, 2, n, generator=generator)
    gate = torch.eye(4)[[0, 1, 3, 2]].reshape(2, 2, 2, 2)
    return [left, right, gate]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        left, right, gate = inputs
        joint = torch.einsum("aic,cjb->aijb", left, right)
        updated = torch.einsum("pqij,aijb->apqb", gate, joint)
        u, s, vh = torch.linalg.svd(updated.flatten(0, 1).flatten(1), full_matrices=False)
        return u.reshape(left.shape[0], 2, -1), s, vh.reshape(s.numel(), 2, right.shape[-1])
