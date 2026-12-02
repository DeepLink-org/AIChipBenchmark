"""TriangleNedelecFirstKindShapeFunctions standalone KernelSwift-style benchmark.

Uses the original Warp shape-function evaluator at synthetic reference-element coordinates.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import warp as wp
from warp._src.fem.space.shape.triangle_shape_function import TriangleNedelecFirstKindShapeFunctions

PROFILES = {'small': {'points': 64, 'degree': 1}, 'expanded': {'points': 1024, 'degree': 1}}
DEFAULT_PROFILE = 'small'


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
    coordinates = torch.rand(profile["points"], 3, generator=generator)
    coordinates = coordinates / coordinates.sum(dim=-1, keepdim=True)
    return [coordinates]


def make_evaluator(weight):
    @wp.kernel(module="unique")
    def evaluate(points: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=wp.vec2)):
        sample, node = wp.tid()
        out[sample, node] = weight(points[sample], node)
    return evaluate


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()
        shape = TriangleNedelecFirstKindShapeFunctions(self.profile["degree"])
        self.count = int(shape.NODES_PER_ELEMENT)
        self.evaluate = make_evaluator(shape.make_element_inner_weight())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coords, = inputs
        points = wp.from_torch(coords.contiguous(), dtype=wp.vec3)
        out = wp.empty((coords.shape[0], self.count), dtype=wp.vec2, device=points.device)
        wp.launch(self.evaluate, dim=out.shape, inputs=[points], outputs=[out], device=points.device)
        return wp.to_torch(out)
