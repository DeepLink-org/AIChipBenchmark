"""Convolution standalone KernelSwift-style benchmark.

NequIP scalar-output l=1 coupling path with radial weights and destination atom reduction.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'mesh-small': {'n': 48, 'edges': 180, 'width': 8}, 'mesh-expanded': {'n': 192, 'edges': 900, 'width': 16}}
DEFAULT_PROFILE = 'mesh-small'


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
    n, e, c = (profile[key] for key in ("n", "edges", "width"))
    coordinates = torch.rand((n, 3), generator=generator)
    features = torch.randn((n, c, 3), generator=generator)
    edges = torch.randint(n, (2, e), generator=generator)
    weights = torch.randn((6, c), generator=generator) / 6**0.5
    projection = torch.randn((c, c), generator=generator) / c**0.5
    return [coordinates, features, edges, weights, projection]


def accumulate(messages, dst, count):
    return messages.new_zeros(count, *messages.shape[1:]).index_add(0, dst, messages)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coordinates, features, edges, weights, projection = inputs
        src, dst = edges
        delta = coordinates[dst] - coordinates[src]
        distance = delta.norm(dim=-1, keepdim=True)
        unit = torch.nn.functional.normalize(delta, dim=-1)
        centers = torch.linspace(0., 1.5, weights.shape[0], device=weights.device)
        radial = torch.exp(-8 * (distance - centers).square()) @ weights
        edge = (features[src] * unit[:, None]).sum(-1) * radial
        degrees = torch.bincount(dst, minlength=len(coordinates)).float().mean().clamp_min(1)
        return (accumulate(edge, dst, len(coordinates)) @ projection) / degrees.sqrt()
