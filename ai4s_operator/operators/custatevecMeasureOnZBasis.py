"""custatevecMeasureOnZBasis standalone KernelSwift-style benchmark.

PyTorch state-vector reference for the documented cuStateVec computation and a fixed representative mode.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn


PROFILES = {'8-qubits': {'qubits': 8, 'batch': 1}, '12-qubits': {'qubits': 12, 'batch': 1}}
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
    width = 1 << profile["qubits"]
    batch = profile["batch"]
    sample = torch.randn(batch, width, dtype=torch.complex64, generator=generator)
    state = sample / torch.linalg.vector_norm(sample, dim=-1, keepdim=True)
    return [state, torch.rand(batch, generator=generator)]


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
        state, draw = inputs
        index = bits(state)
        parity = (index & 1) ^ ((index >> 2) & 1)
        weights = probability(state)
        even = torch.where(parity == 0, weights, 0).sum(-1)
        observed = (draw >= even).to(torch.long)
        collapsed = torch.where(parity == observed[:, None], state, 0)
        collapsed = collapsed / torch.linalg.vector_norm(collapsed, dim=-1, keepdim=True)
        return observed, collapsed
