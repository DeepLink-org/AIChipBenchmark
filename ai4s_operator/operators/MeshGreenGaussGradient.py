"""MeshGreenGaussGradient standalone KernelSwift-style benchmark.

Uses the original PhysicsNeMo FunctionSpec workload and backend.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.nn.functional.derivatives.mesh_green_gauss_gradient.mesh_green_gauss_gradient import MeshGreenGaussGradient

PROFILES = {'upstream-small': {'index': 0}, 'upstream-next': {'index': 1}}
DEFAULT_PROFILE = 'upstream-small'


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
    args, _ = upstream_fixture(profile["index"])
    return list(args)


def upstream_fixture(index):
    for i, case in enumerate(MeshGreenGaussGradient.make_inputs_forward(device="cpu")):
        if i == index:
            return case[1], case[2]
    raise ValueError(f"upstream benchmark profile {index} is unavailable")


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        _, self.options = upstream_fixture(self.profile["index"])

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        options = {key: (value.to(inputs[0].device) if isinstance(value, torch.Tensor) else value)
                   for key, value in self.options.items()}
        return MeshGreenGaussGradient.torch_forward(*inputs, **options)
