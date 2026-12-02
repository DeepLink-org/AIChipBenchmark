"""BiCGSTAB standalone KernelSwift-style benchmark.

Original Warp Krylov iteration on a block-sparse finite-difference system.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import warp as wp
from warp.sparse import bsr_from_triplets
from warp.optim.linear import bicgstab


PROFILES = {'grid-8': {'side': 8, 'velocity': 0.22}, 'grid-20': {'side': 20, 'velocity': 0.22}}
DEFAULT_PROFILE = 'grid-8'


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
    side = profile["side"]
    grid = torch.arange(side**2, dtype=torch.int32).reshape(side, side)
    center = grid.flatten()
    left, right = grid[:, :-1].flatten(), grid[:, 1:].flatten()
    top, bottom = grid[:-1].flatten(), grid[1:].flatten()
    rows = torch.cat((center, left, right, top, bottom))
    cols = torch.cat((center, right, left, bottom, top))
    drift = profile["velocity"]
    values = torch.cat([torch.full(ids.shape, value, dtype=torch.float64)
                        for ids, value in ((center, 4.1), (left, -1 + drift), (right, -1 - drift),
                                           (top, -1.), (bottom, -1.))])
    forcing = torch.randn(center.shape, generator=generator, dtype=torch.float64)
    return [rows, cols, values, forcing]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        rows, cols, values, forcing = inputs
        size = forcing.numel()
        matrix = bsr_from_triplets(size, size, wp.from_torch(rows), wp.from_torch(cols), wp.from_torch(values))
        solution = torch.zeros_like(forcing)
        bicgstab(matrix, wp.from_torch(forcing), wp.from_torch(solution), tol=1e-10, maxiter=1200)
        wp.synchronize_device(matrix.device)
        return solution
