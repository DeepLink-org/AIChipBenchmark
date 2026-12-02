"""InvConv2dLU standalone KernelSwift-style benchmark.

MoFlow invertible channel mixing with explicit LU factors, log determinant and reverse reconstruction.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'side-16': {'side': 16}, 'side-48': {'side': 48}}
DEFAULT_PROFILE = 'side-16'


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
    n = profile["side"]
    x = torch.randn(3, 8, n, n, generator=generator)
    lower = torch.randn(8, 8, generator=generator).tril(-1) * 0.08
    upper = torch.randn(8, 8, generator=generator).triu(1) * 0.08
    log_diag = torch.randn(8, generator=generator) * 0.1
    permutation = torch.randperm(8, generator=generator)
    return [x, lower, upper, log_diag, permutation]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, lower, upper, log_diag, permutation = inputs
        eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        weight = ((lower + eye) @ (upper + torch.diag(log_diag.exp()))).index_select(0, permutation)
        y = torch.nn.functional.conv2d(x, weight[..., None, None])
        rows = y.movedim(1, -1).reshape(-1, x.shape[1])
        restored = torch.linalg.solve(weight, rows.transpose(0, 1)).transpose(0, 1)
        return y, log_diag.sum() * x.shape[-1] * x.shape[-2], restored.reshape_as(y.movedim(1, -1)).movedim(-1, 1)
