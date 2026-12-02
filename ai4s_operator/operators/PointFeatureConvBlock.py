"""PointFeatureConvBlock standalone KernelSwift-style benchmark.

kNN mode of the point-neighbor edge MLP and feature reduction; one synthetic scene.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import torch.nn.functional as F


PROFILES = {'points-small': {'n': 40, 'axis': 5, 'width': 8, 'k': 6}, 'points-expanded': {'n': 120, 'axis': 8, 'width': 12, 'k': 12}}
DEFAULT_PROFILE = 'points-small'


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
    n, c = profile["n"], profile["width"]
    source = torch.rand((n, 3), generator=generator)
    target = source
    scale = 1.0
    source_features = torch.randn((len(source), c), generator=generator)
    target_features = torch.randn((len(target), c), generator=generator)
    w = torch.randn((2*c+3, c), generator=generator) / (2*c+3)**0.5
    o = torch.randn((2*c, c), generator=generator) / (2*c)**0.5
    w2 = torch.randn(w.shape, generator=generator) / (2*c+3)**0.5
    o2 = torch.randn(o.shape, generator=generator) / (2*c)**0.5
    return [source, target, source_features, target_features, w, o, w2, o2, scale]


def point_conv(source, target, source_features, target_features, weights, out, neighbors, metric_scale):
    dst = torch.cdist(target * metric_scale, source * metric_scale).topk(neighbors, largest=False).indices
    offsets = source[dst] - target[:, None]
    target_branch = target_features[:, None].expand(-1, neighbors, -1)
    edge = torch.cat((source_features[dst], target_branch, offsets), dim=-1)
    values = torch.nn.functional.gelu(edge @ weights)
    reductions = torch.cat((values.mean(dim=1), values.amax(dim=1)), dim=-1)
    return reductions @ out


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        source, target, source_features, target_features, w, o, w2, o2, scale = inputs
        k = self.profile["k"]
        first = point_conv(source, target, source_features, target_features, w, o, k, scale)
        value = F.gelu(F.layer_norm(first, (first.shape[-1],)))
        second = point_conv(target, target, value, value, w2, o2, k, 1.0)
        return F.gelu(F.layer_norm(second, (second.shape[-1],)) + target_features)
