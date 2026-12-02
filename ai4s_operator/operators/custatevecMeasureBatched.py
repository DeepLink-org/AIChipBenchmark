"""custatevecMeasureBatched standalone KernelSwift-style benchmark.

PyTorch state-vector reference for the documented cuStateVec computation and a fixed representative mode.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'4-states-8-qubits': {'qubits': 8, 'batch': 4}, '16-states-10-qubits': {'qubits': 10, 'batch': 16}}
DEFAULT_PROFILE = '4-states-8-qubits'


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
    width = 1 << profile["qubits"]
    batch = profile["batch"]
    sample = torch.randn(batch, width, dtype=torch.complex64, generator=generator)
    state = sample / torch.linalg.vector_norm(sample, dim=-1, keepdim=True)
    return [state, torch.rand(batch, 1, generator=generator)]


def probability(state):
    return state.real.square() + state.imag.square()


def bits(state):
    return torch.arange(state.shape[-1], dtype=torch.long, device=state.device)


def sample_index(probabilities, draws):
    cdf = probabilities.cumsum(-1)
    cdf[..., -1] = 1
    return torch.searchsorted(cdf.contiguous(), draws.contiguous(), right=True)


def apply_gate(state, gate):
    return (state.reshape(state.shape[0], -1, gate.shape[-1]) @ gate.T).reshape_as(state)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, draws = inputs
        observed = sample_index(probability(state), draws)
        bit_order = torch.arange(self.profile["qubits"], device=state.device)
        bit_string = ((observed >> bit_order) & 1).to(torch.int32)
        collapsed = torch.scatter(torch.zeros_like(state), 1, observed, state.gather(1, observed))
        collapsed = collapsed / torch.linalg.vector_norm(collapsed, dim=-1, keepdim=True)
        return bit_string, collapsed
