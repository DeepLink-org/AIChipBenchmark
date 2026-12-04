"""attention_pair_bias

Implementation: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py#L341
Profile source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/tests/primitives/triangle_test.py#L191
Ports the unreplicated LayerNorm branch of the official attention-pair-bias test and preserves its affine normalization, query bias, pair projection and attention mask.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-b1-n32-h2': {'batch': 1, 'length': 32, 'heads': 2, 'head_width': 32, 'hidden': 64, 'pair': 16}}
DEFAULT_PROFILE = 'official-b1-n32-h2'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    b, n, c, p = (profile[key] for key in ('batch', 'length', 'hidden', 'pair'))
    def rand(*shape):
        return torch.randn(*shape, generator=generator)
    return [rand(b, n, c), rand(b, n, n, p), torch.rand(b, n, generator=generator) < 0.5,
            rand(c), rand(c), rand(c, c), rand(c), rand(c, c), rand(c, c), rand(c, c), rand(c, c),
            rand(profile['heads'], p), rand(p), rand(p)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, z, mask, wa, ba, wq, bq, wk, wv, wg, wo, wz, wp, bp = inputs
        h, d = self.profile['heads'], self.profile['head_width']
        a = torch.nn.functional.layer_norm(a, (a.shape[-1],), wa, ba)
        def project(weight, bias=None):
            return torch.nn.functional.linear(a, weight, bias).unflatten(-1, (h, d)).transpose(1, 2)
        q, k, v = project(wq, bq), project(wk), project(wv)
        z = torch.nn.functional.layer_norm(z, (z.shape[-1],), wp, bp)
        z = torch.nn.functional.linear(z, wz).permute(0, 3, 1, 2)
        score = q @ k.transpose(-1, -2) / d ** 0.5 + z
        score = score - (~mask[:, None, None, :]).to(score.dtype) * 1e6
        output = (score.softmax(-1) @ v).transpose(1, 2).flatten(2)
        gate = torch.nn.functional.linear(a, wg).sigmoid()
        return torch.nn.functional.linear(output * gate, wo)
