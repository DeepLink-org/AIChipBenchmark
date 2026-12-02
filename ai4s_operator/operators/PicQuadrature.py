"""PicQuadrature standalone KernelSwift-style benchmark.

Runs the actual Warp FEM API on a CPU grid for reproducible finite-element checks.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import warp as wp
import warp.fem as fem

PROFILES = {'grid-8': {'side': 8}, 'grid-32': {'side': 32}}
DEFAULT_PROFILE = 'grid-8'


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
    return [torch.tensor(0.25)]


@fem.integrand
def field(sample: fem.Sample, domain: fem.Domain, offset: float):
    position = domain(sample)
    return wp.sin(position[0] + offset) * wp.cos(position[1])


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        offset, = inputs
        if offset.is_cuda:
            raise RuntimeError("This Warp FEM adapter is a CPU case")
        side = self.profile["side"]
        geometry = fem.Grid2D(res=wp.vec2i(side, side))
        domain = fem.Cells(geometry)
        axis = (torch.arange(side, dtype=torch.float32) + 0.5) / side
        gx, gy = torch.meshgrid(axis, axis, indexing="ij")
        coords = torch.stack((gx.flatten(), gy.flatten()), -1).numpy()
        positions = wp.array(coords, dtype=wp.vec2, device="cpu")
        measure = wp.full(side * side, 1.0 / (side * side), dtype=wp.float32, device="cpu")
        quadrature = fem.PicQuadrature(domain, positions, measure)
        result = fem.integrate(field, quadrature=quadrature, values={"offset": float(offset)}, device="cpu")
        return torch.as_tensor(result)
