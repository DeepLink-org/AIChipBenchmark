"""DistributedIRFFT2 standalone KernelSwift-style benchmark.

Native multi-rank collective. Requires CUDA and a physicsnemo spatial_parallel group configured by the runner.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
from physicsnemo.distributed import DistributedManager
from physicsnemo.distributed.fft import DistributedIRFFT2

PROFILES = {'grid-64': {'side': 64}, 'grid-256': {'side': 256}}
DEFAULT_PROFILE = 'grid-64'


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
    if not torch.distributed.is_initialized():
        raise RuntimeError("Launch distributed workers and configure PhysicsNeMo spatial_parallel before constructing inputs")
    group = DistributedManager().group("spatial_parallel")
    ranks = torch.distributed.get_world_size(group=group)
    rank = torch.distributed.get_rank(group=group)
    side = profile["side"]
    if side % ranks:
        raise ValueError("spatial_parallel size must divide both grid dimensions")
    value = torch.randn(2, side, side, generator=generator)
    value = torch.fft.rfft2(value, norm="ortho").chunk(ranks, dim=-2)[rank].contiguous()
    return [value.to(torch.device("cuda", torch.cuda.current_device()))]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        value, = inputs
        side = self.profile["side"]
        return DistributedIRFFT2.apply(value, (side, side), (-2, -1), "ortho")
