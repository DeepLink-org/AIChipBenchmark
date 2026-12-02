"""solve_triangular standalone KernelSwift-style benchmark.

Native Warp operation batched over independently generated scientific inputs.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import warp as wp
from warp._src.fem.linalg import solve_triangular as operation


PROFILES = {'cells-128': {'cells': 128}, 'cells-4096': {'cells': 4096}}
DEFAULT_PROFILE = 'cells-128'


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
    a = torch.randn(profile["cells"], 3, 3, generator=generator).triu(1)
    r = a + torch.diag_embed(1 + torch.rand(profile["cells"], 3, generator=generator))
    return [r, torch.randn(profile["cells"], 3, generator=generator)]


@wp.kernel
def compute(r: wp.array(dtype=wp.mat33), b: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = operation(r[i], b[i])


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        arrays = [wp.from_torch(inputs[0].contiguous(), dtype=wp.mat33), wp.from_torch(inputs[1].contiguous(), dtype=wp.vec3)]
        device = arrays[0].device
        out = wp.empty(len(inputs[0]), dtype=wp.vec3, device=device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(inputs[0].device)) if inputs[0].is_cuda else None
        wp.launch(compute, dim=len(inputs[0]), inputs=arrays, outputs=[out], device=device, stream=stream)
        return wp.to_torch(out)
