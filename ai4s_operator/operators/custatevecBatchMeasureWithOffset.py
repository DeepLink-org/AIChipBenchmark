"""custatevecBatchMeasureWithOffset standalone KernelSwift-style benchmark.

Offset-aware state-vector sampling reference using contiguous partial-state shards and their global probability sums.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'qubits-10': {'qubits': 10, 'shards': 4}, 'qubits-16': {'qubits': 16, 'shards': 8}}
DEFAULT_PROFILE = 'qubits-10'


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
    size, shards = 2**profile["qubits"], profile["shards"]
    state = torch.randn(4, shards, size // shards, dtype=torch.complex128, generator=generator)
    random = torch.rand(4, 8, dtype=torch.float64, generator=generator)
    return [state, random, torch.tensor([0, 1, 3, 7])]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, random, ordering = inputs
        probability = state.abs().square()
        norms = probability.sum(-1)
        ends = norms.cumsum(-1)
        threshold = random * ends[:, -1:]
        ranks = torch.searchsorted(ends, threshold, right=True).clamp_max(norms.shape[-1] - 1)
        offsets = ends - norms
        local_sample = (threshold - offsets.gather(1, ranks)).clamp_min(0)
        batch = torch.arange(state.shape[0], device=state.device)[:, None]
        partial = probability[batch, ranks].cumsum(-1)
        local_index = torch.searchsorted(partial, local_sample.unsqueeze(-1), right=True).squeeze(-1)
        local_index = local_index.clamp_max(probability.shape[-1] - 1)
        index = ranks * probability.shape[-1] + local_index
        return (index[..., None] >> ordering) & 1
