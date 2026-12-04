"""DotAlphaModule

Source: https://github.com/liyy2/E2Former/blob/7b60ac0a8099b91b5fd475c6420dae09931fc7bb/src/layers/attention/alpha.py
Computes E2Former attention logits using real spherical-harmonic polynomials, gathered neighbor coefficients and the source radial weighting network.
Harmonic basis: https://github.com/e3nn/e3nn/blob/2aa7f58/e3nn/o3/_spherical_harmonics.py#L193
"""

from __future__ import annotations

import torch
from torch import nn
import math
from torch import Tensor

PROFILES = {'default-small': {'nodes': 64, 'neighbors': 8}, 'expanded': {'nodes': 256, 'neighbors': 20}}
DEFAULT_PROFILE = 'default-small'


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
    nodes, neighbors = profile['nodes'], profile['neighbors']
    return [torch.randn(nodes, neighbors, 512, generator=generator),
            torch.randn(nodes, 16, 256, generator=generator),
            torch.randn(nodes, neighbors, 3, generator=generator),
            torch.randint(nodes, (nodes, neighbors), generator=generator)]


# MIT License
#
# Euclidean neural networks (e3nn) Copyright (c) 2020, The Regents of the
# University of California, through Lawrence Berkeley National Laboratory
# (subject to receipt of any required approvals from the U.S. Dept. of Energy), 
# Ecole Polytechnique Federale de Lausanne (EPFL), Free University of Berlin 
# and Kostiantyn Lapchevskyi. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy 
# of this software and associated documentation files (the "Software"), to deal 
# in the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the 
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE 
# SOFTWARE.

def _spherical_harmonics(lmax: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    sh_0_0 = torch.ones_like(x)
    if lmax == 0:
        return torch.stack([sh_0_0], dim=-1)
    sh_1_0 = math.sqrt(3) * x
    sh_1_1 = math.sqrt(3) * y
    sh_1_2 = math.sqrt(3) * z
    if lmax == 1:
        return torch.stack([sh_0_0, sh_1_0, sh_1_1, sh_1_2], dim=-1)
    sh_2_0 = math.sqrt(15) * x * z
    sh_2_1 = math.sqrt(15) * x * y
    y2 = y.pow(2)
    x2z2 = x.pow(2) + z.pow(2)
    sh_2_2 = math.sqrt(5) * (y2 - 1 / 2 * x2z2)
    sh_2_3 = math.sqrt(15) * y * z
    sh_2_4 = 1 / 2 * math.sqrt(15) * (z.pow(2) - x.pow(2))
    if lmax == 2:
        return torch.stack([sh_0_0, sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4], dim=-1)
    sh_3_0 = 1 / 6 * math.sqrt(42) * (sh_2_0 * z + sh_2_4 * x)
    sh_3_1 = math.sqrt(7) * sh_2_0 * y
    sh_3_2 = 1 / 8 * math.sqrt(168) * (4.0 * y2 - x2z2) * x
    sh_3_3 = 1 / 2 * math.sqrt(7) * y * (2.0 * y2 - 3.0 * x2z2)
    sh_3_4 = 1 / 8 * math.sqrt(168) * z * (4.0 * y2 - x2z2)
    sh_3_5 = math.sqrt(7) * sh_2_4 * y
    sh_3_6 = 1 / 6 * math.sqrt(42) * (sh_2_4 * z - sh_2_0 * x)
    if lmax == 3:
        return torch.stack([sh_0_0, sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4, sh_3_0, sh_3_1, sh_3_2, sh_3_3, sh_3_4, sh_3_5, sh_3_6], dim=-1)


def spherical_harmonics(degree, vectors, normalize=True, normalization='integral'):
    if degree not in (0, 1, 2, 3):
        raise ValueError('This benchmark supports harmonic degrees 0–3')
    if normalize:
        vectors = torch.nn.functional.normalize(vectors, dim=-1)
    result = _spherical_harmonics(degree, *vectors.unbind(dim=-1))[..., degree ** 2: (degree + 1) ** 2]
    if normalization == 'integral':
        return result / math.sqrt(4 * math.pi)
    return result



class SmoothLeakyReLU(nn.Module):
    def __init__(self, negative_slope=0.2):
        super().__init__()
        self.alpha = negative_slope
    def forward(self, x):
        return (1 - self.alpha) * x * torch.sigmoid(x) + self.alpha * x
    def extra_repr(self):
        return "negative_slope={}".format(self.alpha)


class RadialFunction(nn.Module):
    def __init__(self, channels_list, use_layer_norm=True):
        super().__init__()
        modules = []
        input_channels = channels_list[0]
        for i in range(len(channels_list)):
            if i == 0:
                continue
            modules.append(nn.Linear(input_channels, channels_list[i], bias=True))
            input_channels = channels_list[i]
            if i == len(channels_list) - 1:
                break
            if use_layer_norm:
                modules.append(nn.LayerNorm(channels_list[i]))
            modules.append(nn.SiLU())
        self.net = nn.Sequential(*modules)
    def forward(self, inputs):
        return self.net(inputs)


class SO3_Linear_e2former(nn.Module):
    def __init__(self, in_features, out_features, lmax, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lmax = lmax
        self.weight = nn.Parameter(
            torch.randn((self.lmax + 1), out_features, in_features)
        )
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(out_features))
        expand_index = torch.zeros([(lmax + 1) ** 2]).long()
        for l in range(lmax + 1):
            start_idx = l**2
            length = 2 * l + 1
            expand_index[start_idx : (start_idx + length)] = l
        self.register_buffer("expand_index", expand_index)
    def forward(self, input_embedding):
        output_shape = input_embedding.shape[:-2]
        l_sum, hidden = input_embedding.shape[-2:]
        input_embedding = input_embedding.reshape(
            [output_shape.numel()] + [l_sum, hidden]
        )
        weight = torch.index_select(
            self.weight, dim=0, index=self.expand_index
        )
        out = torch.einsum("bmi, moi -> bmo", input_embedding, weight)
        bias = self.bias.view(1, 1, self.out_features)
        out[:, 0:1, :] = out.narrow(1, 0, 1) + bias
        out = out.reshape(output_shape + (l_sum, self.out_features))
        return out


class DotAlpha(nn.Module):
    """
    Dot product based alpha computation with spherical harmonics.
    Re-implementation of DotAlphaModule structure.
    """
    def __init__(
        self,
        irreps_node_input,
        num_attn_heads,
        attn_scalar_head,
        attn_weight_input_dim,
        edge_channel_list,
        lmax,
        small_version=False,
    ):
        super().__init__()
        self.num_attn_heads = num_attn_heads
        self.attn_scalar_head = attn_scalar_head
        self.lmax = lmax
        self.scalar_dim = irreps_node_input
        dim_factor = 8 if small_version else 1
        self.attn_dim = attn_weight_input_dim // dim_factor
        self.dot_linear = SO3_Linear_e2former(
            self.scalar_dim,
            self.attn_dim,
            lmax=lmax,
        )
        self.alpha_norm = nn.LayerNorm(attn_scalar_head)
        self.alpha_dot = nn.Parameter(
            torch.randn(num_attn_heads, attn_scalar_head)
        )
        std = 1.0 / math.sqrt(attn_scalar_head)
        nn.init.uniform_(self.alpha_dot, -std, std)
        self.fc_m0 = nn.Linear(
            2 * self.attn_dim * (lmax + 1),
            num_attn_heads * attn_scalar_head,
        )
        self.rad_func_m0 = RadialFunction(
            edge_channel_list + [2 * self.attn_dim * (lmax + 1)]
        )
        self.alpha_act = SmoothLeakyReLU(0.2)
    def forward(
        self, 
        x_edge: Tensor, 
        node_irreps_input: Tensor, 
        edge_vec: Tensor, 
        f_sparse_idx_node: Tensor
    ) -> Tensor:
        f_N1 = node_irreps_input.shape[0]
        # Linear projection
        node_irreps_input_dot = self.dot_linear(node_irreps_input) 
        x_0_extra = []
        for l in range(self.lmax + 1):
            rij_l = spherical_harmonics(
                l, edge_vec, normalize=True
            ).unsqueeze(dim=-1)
            node_l = node_irreps_input_dot[:, l**2 : (l + 1) ** 2]
            # i-end
            x_0_extra.append(torch.sum(rij_l * node_l.unsqueeze(dim=1), dim=-2))
            # j-end
            x_0_extra.append(torch.sum(rij_l * node_l[f_sparse_idx_node], dim=-2))
        # Compute alpha
        edge_m0 = self.rad_func_m0(x_edge)
        x_0_alpha = self.fc_m0(torch.cat(x_0_extra, dim=-1) * edge_m0)  
        x_0_alpha = x_0_alpha.reshape(
            f_N1, -1, self.num_attn_heads, self.attn_scalar_head
        )
        x_0_alpha = self.alpha_norm(x_0_alpha)
        x_0_alpha = self.alpha_act(x_0_alpha)
        alpha = torch.einsum("qeik, ik -> qei", x_0_alpha, self.alpha_dot)
        return alpha


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operation = DotAlpha(256, 32, 16, 256, [512, 128, 128], 3, False)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return self.operation(*inputs)
