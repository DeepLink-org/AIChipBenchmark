"""FactorizedSpectralConv3d standalone KernelSwift-style benchmark.

Calls the original PaddleScience spectral layer, with a forward-only Torch–Paddle tensor bridge.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import paddle
from ppsci.arch.fno_block import FactorizedSpectralConv3d

PROFILES = {'small-grid': {'grid': (16, 16, 16), 'channels': 4, 'modes': 4}, 'expanded-grid': {'grid': (32, 32, 32), 'channels': 8, 'modes': 6}}
DEFAULT_PROFILE = 'small-grid'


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
    return [torch.randn(1, profile["channels"], *profile["grid"], generator=generator)]


def paddle_tensor(tensor):
    return paddle.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(tensor.detach().contiguous()))


def to_torch(tensor):
    return torch.from_dlpack(paddle.utils.dlpack.to_dlpack(tensor.detach()))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile["channels"]
        self.operation = FactorizedSpectralConv3d(channels, channels, n_modes=(self.profile["modes"],) * 3, factorization="cp", rank=0.5)
        self.operation.eval()
        self.paddle_device = "cpu"

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        device = f"gpu:{x.device.index or 0}" if x.is_cuda else "cpu"
        if self.paddle_device != device:
            self.operation.to(device=device)
            self.paddle_device = device
        return to_torch(self.operation(paddle_tensor(x)))
