"""RGCNConv standalone KernelSwift-style benchmark.

Calls the original PGL layer on a synthetic rectangular neighbor graph. The Torch–Paddle bridge is forward-only.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import paddle
import pgl

PROFILES = {'grid-64': {'side': 8, 'channels': 16, 'heads': 4}, 'grid-1024': {'side': 32, 'channels': 32, 'heads': 4}}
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
    side, channels = profile["side"], profile["channels"]
    index = torch.arange(side * side).reshape(side, side)
    forward_edges = [torch.stack((index[:, :-1].flatten(), index[:, 1:].flatten()), -1),
                     torch.stack((index[:-1, :].flatten(), index[1:, :].flatten()), -1)]
    orthogonal = [torch.cat((edges, edges.flip(-1)), dim=0) for edges in forward_edges]
    x = torch.randn(side * side, channels, generator=generator)
    return [x, *orthogonal]


def paddle_tensor(tensor):
    return paddle.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(tensor.detach().contiguous()))


def to_torch(tensor):
    return torch.from_dlpack(paddle.utils.dlpack.to_dlpack(tensor.detach()))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        channels = self.profile["channels"]
        heads = self.profile["heads"]
        self.operation = pgl.nn.RGCNConv(channels, channels, ["horizontal", "vertical"], num_bases=2)
        self.operation.eval()
        self.paddle_device = "cpu"

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, *edges = inputs
        device = f"gpu:{x.device.index or 0}" if x.is_cuda else "cpu"
        if self.paddle_device != device:
            self.operation.to(device=device)
            self.paddle_device = device
        graph = {relation: pgl.Graph(num_nodes=x.shape[0], edges=paddle_tensor(e))
                 for relation, e in zip(("horizontal", "vertical"), edges)}
        return to_torch(self.operation(graph, paddle_tensor(x)))
