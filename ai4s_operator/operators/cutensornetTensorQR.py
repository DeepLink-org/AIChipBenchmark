"""cutensornetTensorQR standalone KernelSwift-style benchmark.

Tensor split QR reference. The first two modes are grouped on the left and the other modes on the right.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'12-by-12': {'left': 3, 'right': 4}, '64-by-64': {'left': 8, 'right': 8}}
DEFAULT_PROFILE = '12-by-12'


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
    left, right = profile["left"], profile["right"]
    return [torch.randn(left, right, left, right, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        tensor, = inputs
        left, right = tensor.shape[:2], tensor.shape[2:]
        q, r = torch.linalg.qr(tensor.flatten(0, 1).flatten(1), mode="reduced")
        return q.reshape(*left, q.shape[-1]), r.reshape(r.shape[0], *right)
