"""cutensornetStateApplyControlledTensorOperator standalone KernelSwift-style benchmark.

Representative state-vector reference for the tensor-network state update.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'8-qubits': {'qubits': 8}, '12-qubits': {'qubits': 12}}
DEFAULT_PROFILE = '8-qubits'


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
    state = torch.randn(1 << profile["qubits"], dtype=torch.complex64, generator=generator)
    state = torch.nn.functional.normalize(state, dim=-1)
    return [state, torch.tensor([[0, 1], [1, 0]], dtype=state.dtype)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, gate = inputs
        blocks = state.reshape(-1, 2, 2)
        active = blocks[:, 1] @ gate.T
        return torch.stack((blocks[:, 0], active), dim=1).reshape_as(state)
