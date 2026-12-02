"""ConvSE3 standalone KernelSwift-style benchmark.

Tensor field convolution for scalar and vector fibers on a 3D graph, with relative directions, radial filters and neighbor reduction.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'atoms-64': {'atoms': 64}, 'atoms-256': {'atoms': 256}}
DEFAULT_PROFILE = 'atoms-64'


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
    n = profile["atoms"]
    p = torch.rand(n, 3, generator=generator)
    scalar = torch.randn(n, 4, generator=generator)
    vector = torch.randn(n, 4, 3, generator=generator)
    dst = torch.arange(n).repeat_interleave(4)
    src = (dst + torch.arange(1, 5).repeat(n)) % n
    return [p, scalar, vector, src, dst, torch.randn(4, 4, 4, generator=generator) * 0.25]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        p, scalar, vector, src, dst, weight = inputs
        delta = p[dst] - p[src]
        radius = delta.norm(dim=-1, keepdim=True)
        direction = delta / radius.clamp_min(1e-8)
        projected = (vector[src] * direction[:, None]).sum(dim=-1)
        scalar_message = (scalar[src] @ weight[0]) + projected @ weight[1]
        vector_message = torch.einsum("eci,co->eoi", vector[src], weight[2])
        vector_message = vector_message + (scalar[src] @ weight[3])[..., None] * direction[:, None]
        gate = (-radius.square()).exp()
        return (torch.zeros_like(scalar).index_add(0, dst, scalar_message * gate),
                torch.zeros_like(vector).index_add(0, dst, vector_message * gate[..., None]))
