"""SDFMesh standalone KernelSwift-style benchmark.

Calls PaddleScience signed-distance geometry containment with an analytic box SDF.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import numpy as np
from ppsci.geometry.mesh import SDFMesh

PROFILES = {'points-256': {'count': 256}, 'points-8192': {'count': 8192}}
DEFAULT_PROFILE = 'points-256'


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
    return [3 * torch.rand(profile["count"], 3, generator=generator) - 1.5]


def positive_inside_box(points, *args, **kwargs):
    offset = np.abs(points) - 1.0
    outside = np.linalg.norm(offset.clip(0), axis=-1)
    return -(outside + np.minimum(offset.max(-1), 0))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        vertices = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                             [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=np.float32)
        faces = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7], [0,1,5], [0,5,4],
                          [1,2,6], [1,6,5], [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
        tri = vertices[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
        self.operation = SDFMesh(tri, normal, positive_inside_box)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, = inputs
        result = self.operation.is_inside(points.detach().cpu().numpy())
        return torch.as_tensor(result, device=points.device)
