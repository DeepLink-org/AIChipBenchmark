"""FractionalPoisson standalone KernelSwift-style benchmark.

Runs PaddleScience's original disk-based fractional Poisson residual with analytic synthetic values.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import paddle
from ppsci.geometry import Disk
from ppsci.equation import FractionalPoisson

PROFILES = {'disk-32': {'points': 32, 'steps': 16}, 'disk-96': {'points': 96, 'steps': 28}}
DEFAULT_PROFILE = 'disk-32'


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
    theta = torch.arange(profile["points"], dtype=torch.float64) * (2 * torch.pi / profile["points"])
    return [torch.stack((0.35 * torch.cos(theta), 0.35 * torch.sin(theta)), -1)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        points, = inputs
        if points.is_cuda:
            raise RuntimeError("The PaddleScience fractional Poisson reference uses a CPU Paddle runtime")
        op = FractionalPoisson(1.5, Disk([0.0, 0.0], 1.0), (self.profile["steps"], 32))
        locations = op.get_x(points.detach().cpu().numpy())
        x = paddle.to_tensor(locations[:, 0:1], dtype="float32")
        y = paddle.to_tensor(locations[:, 1:2], dtype="float32")
        field = (1.0 - x**2 - y**2).clip(min=0) ** 1.75
        result = op.equations["fpde"]({"x": x, "y": y, "u": field})
        return torch.from_numpy(result.numpy())
