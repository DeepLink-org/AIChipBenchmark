"""custatevecComputeExpectationBatched standalone KernelSwift-style benchmark.

Expectation values for a batch of state vectors and three Hermitian observables. This is a CPU numerical reference for the C API.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'qubits-5': {'qubits': 5, 'batch': 3}, 'qubits-9': {'qubits': 9, 'batch': 8}}
DEFAULT_PROFILE = 'qubits-5'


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
    state = torch.randn((profile["batch"], 2 ** profile["qubits"]), dtype=torch.complex128, generator=generator)
    state = state / torch.linalg.vector_norm(state, dim=-1, keepdim=True)

    x = torch.tensor([[0, 1], [1, 0]], dtype=state.dtype)
    z = torch.tensor([[1, 0], [0, -1]], dtype=state.dtype)
    return [state, torch.stack((torch.kron(x, z), torch.kron(z, x), torch.kron(z, z)))]


def apply_local(state, matrix, modes):
    batch, size = state.shape
    qubits = size.bit_length() - 1
    axes = tuple(qubits - bit for bit in modes)
    order = (0,) + tuple(axis for axis in range(1, qubits + 1) if axis not in axes) + axes
    inverses = tuple(order.index(axis) for axis in range(qubits + 1))
    moved = state.reshape(batch, *([2] * qubits)).permute(order)
    updated = torch.einsum("boi,bni->bno", matrix.expand(batch, -1, -1), moved.reshape(batch, -1, 2 ** len(axes)))
    return updated.reshape(moved.shape).permute(inverses).reshape_as(state)


def observed_bits(state, modes):
    index = torch.arange(state.shape[-1], device=state.device)
    return sum(((index >> bit) & 1) << order for order, bit in enumerate(modes))


def project_state(state, weights):
    projected = state * weights
    return projected / torch.linalg.vector_norm(projected, dim=-1, keepdim=True)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, observables = inputs
        applied = torch.stack([apply_local(state, operator, (0, 3)) for operator in observables], dim=1)
        return torch.einsum("bs,bos->bo", state.conj(), applied).real
