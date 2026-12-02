"""TetrahedronNonConformingPolynomialShapeFunctions standalone KernelSwift-style benchmark.

Original Warp basis evaluation on reference-element coordinates.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import warp as wp
from warp._src.fem.space.shape.tet_shape_function import TetrahedronNonConformingPolynomialShapeFunctions


PROFILES = {'points-64': {'count': 64, 'degree': 1}, 'points-1024': {'count': 1024, 'degree': 2}}
DEFAULT_PROFILE = 'points-64'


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
    coords = torch.rand(profile["count"], 3, generator=generator)
    coords = coords / (1 + coords.sum(dim=-1, keepdim=True))
    return [coords]


def evaluator(weight):
    @wp.kernel(module="unique")
    def evaluate(points: wp.array(dtype=wp.vec3), output: wp.array2d(dtype=wp.float32)):
        point, basis = wp.tid()
        output[point, basis] = weight(points[point], basis)
    return evaluate


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        wp.init()
        shape = TetrahedronNonConformingPolynomialShapeFunctions(self.profile["degree"])
        self.count = int(shape.NODES_PER_ELEMENT)
        self.eval_basis = evaluator(shape.make_element_inner_weight())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coords, = inputs
        points = wp.from_torch(coords.contiguous(), dtype=wp.vec3)
        result = wp.empty((coords.shape[0], self.count), dtype=wp.float32, device=points.device)
        wp.launch(self.eval_basis, dim=result.shape, inputs=[points], outputs=[result], device=points.device)
        return wp.to_torch(result)
