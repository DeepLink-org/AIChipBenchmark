"""cutensornetStateApplyControlledTensorOperator

Implementation: https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/index.html
Profile source: https://github.com/NVIDIA/cuQuantum/blob/1140a19c6fbf899b8e5a93c4efdb900d64cf5836/python/samples/bindings/cutensornet/state/amplitudes_mcg_example.py
Runs the official six-qubit open controlled-X chain, via the control mask at each gate application.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-6qubit': {'qubits': 6}}
DEFAULT_PROFILE = 'official-6qubit'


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
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / 2 ** 0.5
    cx = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    gates = (h, cx)
    return [h]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        h, = inputs
        n = self.profile['qubits']
        index = torch.arange(2 ** n, device=h.device)
        state = h.new_zeros(index.shape)
        state[0] = h[0, 0]
        state[1 << (n - 1)] = h[1, 0]
        for i in range(1, n):
            control = (index >> (n - i)) & 1
            state = state[index ^ (control << (n - i - 1))]
        return state.reshape((2,) * n)
