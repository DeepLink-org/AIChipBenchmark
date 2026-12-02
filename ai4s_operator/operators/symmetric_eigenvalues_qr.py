"""symmetric_eigenvalues_qr standalone KernelSwift-style benchmark.

Original Warp QR eigensolver for symmetric 3×3 stress tensors.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import warp as wp
from warp._src.fem.linalg import symmetric_eigenvalues_qr


PROFILES = {'stress-64': {'count': 64}, 'stress-1024': {'count': 1024}}
DEFAULT_PROFILE = 'stress-64'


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
    sample = torch.randn(profile["count"], 3, 3, generator=generator)
    return [(0.5 * (sample + sample.mT)).contiguous()]


@wp.kernel
def principal_stress(matrices: wp.array(dtype=wp.mat33), values: wp.array(dtype=wp.vec3)):
    index = wp.tid()
    sigma, vectors = symmetric_eigenvalues_qr(matrices[index], wp.float32(1e-7))
    values[index] = sigma


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        stress, = inputs
        matrix = wp.from_torch(stress.contiguous(), dtype=wp.mat33)
        values = wp.empty(stress.size(0), dtype=wp.vec3, device=matrix.device)
        wp.launch(principal_stress, dim=stress.size(0), inputs=[matrix], outputs=[values], device=matrix.device)
        return wp.to_torch(values).sort(dim=-1).values
