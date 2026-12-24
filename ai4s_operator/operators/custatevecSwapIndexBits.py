"""custatevecSwapIndexBits

Source: https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/api/functions.html#custatevecswapindexbits
Catalog ref: ai4s_ops.xlsx · AI4S 算子第 432 行 (cuStateVec, L3)
Quantum statevector index-bit pair swapping with optional mask bitstring filtering expressed as pure PyTorch ops.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {
    "qubits-8": {"qubits": 8, "swaps": ((0, 4), (1, 5)), "mask_bits": (7,), "mask_vals": (1,)},
    "qubits-12": {"qubits": 12, "swaps": ((0, 6), (1, 7), (2, 8)), "mask_bits": (11,), "mask_vals": (1,)},
}
DEFAULT_PROFILE = "qubits-8"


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
    dim = 1 << profile["qubits"]
    real = torch.randn(dim, generator=generator, dtype=torch.float64)
    imag = torch.randn(dim, generator=generator, dtype=torch.float64)
    state = torch.complex(real, imag)
    state = state / state.norm()
    return [state]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        dim = 1 << int(self.profile["qubits"])
        basis = torch.arange(dim, dtype=torch.int64)
        swapped = basis.clone()
        for b0, b1 in self.profile["swaps"]:
            bit0 = (swapped >> b0) & 1
            bit1 = (swapped >> b1) & 1
            diff = bit0 ^ bit1
            swapped = swapped ^ (diff << b0) ^ (diff << b1)

        mask = torch.ones(dim, dtype=torch.bool)
        for mb, mv in zip(self.profile["mask_bits"], self.profile["mask_vals"]):
            mask = mask & (((basis >> mb) & 1) == mv)
        perm = torch.where(mask, swapped, basis)
        self.register_buffer("perm", perm)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state, = inputs
        return state.index_select(-1, self.perm)
