"""cudssExecute standalone KernelSwift-style benchmark.

Runs cuDSS analysis, numerical factorization and solve through NVIDIA nvmath-python. Requires CUDA and cuDSS.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from nvmath.sparse.advanced import DirectSolver

PROFILES = {'csr-128': {'size': 128}, 'csr-4096': {'size': 4096}}
DEFAULT_PROFILE = 'csr-128'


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
    n = profile["size"]
    row = torch.arange(n).repeat_interleave(3)
    column = (row + torch.tensor([-1, 0, 1]).repeat(n)).clamp(0, n - 1)
    three_values = torch.tensor([-1.0, 4.0, -1.0], dtype=torch.float64).repeat(n)
    keep = ((row != 0) | (torch.arange(3 * n) % 3 != 0)) & ((row != n - 1) | (torch.arange(3 * n) % 3 != 2))
    row = row[keep]
    counts = torch.bincount(row, minlength=n)
    row_ptr = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
    return [row_ptr, column[keep], three_values[keep], torch.rand(n, dtype=torch.float64, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        row_ptr, columns, values, rhs = inputs
        if not values.is_cuda:
            raise RuntimeError("Run the cuDSS case with CUDA inputs and installed nvmath-python / cuDSS")
        matrix = torch.sparse_csr_tensor(row_ptr, columns, values, size=(rhs.shape[0], rhs.shape[0]))
        with DirectSolver(matrix, rhs) as solver:
            solver.plan()
            solver.factorize()
            return solver.solve()
