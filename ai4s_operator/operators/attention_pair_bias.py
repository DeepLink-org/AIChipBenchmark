"""attention_pair_bias standalone KernelSwift-style benchmark.

Single/pair layer normalization, projected pair bias, masked attention, and output gating for the standard layer-norm path.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'tokens-32': {'tokens': 32}, 'tokens-128': {'tokens': 128}}
DEFAULT_PROFILE = 'tokens-32'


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
    n, c, heads = profile["tokens"], 32, 4
    a = torch.randn(2, n, c, generator=generator)
    z = torch.randn(2, n, n, 8, generator=generator)
    mask = torch.arange(n).expand(2, -1) < n - 3
    weights = [torch.randn(c, c, generator=generator) * c ** -0.5 for _ in range(5)]
    return [a, z, mask, torch.randn(heads, 8, generator=generator) * 8 ** -0.5, *weights]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        a, z, mask, pair_weight, wq, wk, wv, wg, wo = inputs
        norm = torch.nn.functional.layer_norm(a, (a.shape[-1],))
        batch, n, c = norm.shape
        q, k, v = [torch.nn.functional.linear(norm, w).reshape(batch, n, 4, c // 4).transpose(1, 2)
                   for w in (wq, wk, wv)]
        bias = torch.nn.functional.linear(torch.nn.functional.layer_norm(z, (z.shape[-1],)), pair_weight)
        bias = bias.permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], -torch.inf)
        context = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        context = context.transpose(1, 2).reshape(batch, n, c)
        return torch.nn.functional.linear(context * torch.nn.functional.linear(norm, wg).sigmoid(), wo)
