"""custatevecBatchMeasureWithOffset

Implementation: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/samples/custatevec/custatevec/mgpu_batch_measure.cu
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/samples/custatevec/custatevec/mgpu_batch_measure.cu
Runs the official nonzero-offset measurement arithmetic on the four sub-statevectors using local tensors; selects an offset and collapses the chosen local bit string over all shards.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-4shards-2qubit': {'shards': 4, 'local_qubits': 2}}
DEFAULT_PROFILE = 'official-4shards-2qubit'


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
    return [torch.tensor([0j, 0.125j, 0.25j, 0.375j, 0j, -0.125j, -0.25j, -0.375j, (0.125+0j), (0.125-0.125j), (0.125-0.25j), (0.125-0.375j), (-0.125+0j), (-0.125-0.125j), (-0.125-0.25j), (-0.125-0.375j)], dtype=torch.complex128).reshape(4, 4),
            torch.tensor(0.72, dtype=torch.float64)]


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
        states, random = inputs
        probability = states.abs().square()
        ends = probability.sum(-1).cumsum(-1)
        draw_value = random * ends[-1]
        shard = torch.searchsorted(ends, draw_value, right=True).clamp_max(states.shape[0] - 1)
        offset = torch.cat((ends.new_zeros((1,)), ends[:-1]))[shard]
        local = torch.searchsorted(probability[shard].cumsum(-1), draw_value - offset, right=True).clamp_max(states.shape[1] - 1)
        selected = states.masked_fill(indices(states) != local, 0)
        collapsed = selected / selected.norm()
        return bitpack(local, (1, 0)), collapsed
