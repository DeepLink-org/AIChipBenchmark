"""custatevecMeasureBatched

Implementation: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/samples/custatevec/custatevec/batched_measure.cu
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/samples/custatevec/custatevec/batched_measure.cu
Measures the official three-qubit states with the sample random draws and bit order.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-2x3qubit': {'qubits': 3, 'batch': 2}}
DEFAULT_PROFILE = 'official-2x3qubit'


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
    return [torch.tensor([0j, 0.1j, (0.1+0.1j), (0.1+0.2j), (0.2+0.2j), (0.3+0.3j), (0.3+0.4j), (0.4+0.5j), 0j, 0.1j, (0.1+0.1j), (0.1+0.2j), (0.2+0.2j), (0.3+0.3j), (0.3+0.4j), (0.4+0.5j)], dtype=torch.complex128).reshape(2, 8),
            torch.tensor([0.009, 0.5], dtype=torch.float64)]


def bitpack(index, wires):
    result = torch.zeros_like(index)
    for out_bit, in_bit in enumerate(wires):
        result = result | (((index >> in_bit) & 1) << out_bit)
    return result


def indices(state):
    return torch.arange(state.shape[-1], device=state.device)


def grouped_probability(state, labels, count):
    full_index = labels.expand_as(state)
    probability = state.abs().square()
    return probability.new_zeros((*state.shape[:-1], count)).scatter_add(-1, full_index, probability)


def collapse(state, mask):
    selected = state.masked_fill(~mask, 0)
    norm = selected.norm(dim=-1, keepdim=True)
    return selected / torch.where(norm > 0, norm, 1)


def draw(probability, random):
    cdf = probability.cumsum(dim=-1)
    return torch.searchsorted(cdf.contiguous(), (random * cdf[..., -1:]).contiguous(), right=True).clamp_max(cdf.shape[-1] - 1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, random = inputs
        selected = draw(state.abs().square(), random.unsqueeze(-1)).squeeze(-1)
        return bitpack(selected, (2, 1, 0)), collapse(state, indices(state) == selected.unsqueeze(-1))
