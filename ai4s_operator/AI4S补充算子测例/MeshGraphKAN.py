# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MeshGraphKAN

Implementation: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/physicsnemo/models/meshgraphnet/meshgraphkan.py#L46
Profile source: https://github.com/NVIDIA/physicsnemo/blob/67ad379747166f04d28c152cea04b7c52b8c5381/test/models/meshgraphnet/test_meshgraphkan.py#L37
Complete default MeshGraphKAN forward on the official two 20-node graphs. The graph is passed as edge indices and the default Fourier KAN replaces the node encoder.
"""

from __future__ import annotations

import torch
from torch import nn
import math

PROFILES = {'official-2graphs-20nodes': {'nodes': 40, 'edges': 24, 'seed': 0}}
DEFAULT_PROFILE = 'official-2graphs-20nodes'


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
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(profile['seed'])
        Model._create_path()
        node = torch.randn(profile['nodes'], 4)
        edge = torch.randn(profile['edges'], 3)
    return [node, edge, torch.tensor([[12, 15, 0, 3, 3, 7, 9, 19, 18, 4, 6, 12, 25, 35, 35, 20, 38, 23, 37, 39, 39, 39, 34, 27], [1, 6, 7, 14, 17, 5, 13, 8, 9, 19, 16, 19, 20, 21, 29, 20, 30, 23, 31, 38, 22, 20, 20, 24]], dtype=torch.long)]


class KolmogorovArnoldNetwork(nn.Module):
    """
    Kolmogorov–Arnold Network (KAN) layer using Fourier-based function approximation.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input features.
    output_dim : int
        Dimensionality of the output features.
    num_harmonics : int, optional
        Number of Fourier harmonics to use (default: 5).
    add_bias : bool, optional
        Whether to include an additive bias term (default: True).
    """

    def __init__(self, input_dim, output_dim, num_harmonics=5, add_bias=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_harmonics = num_harmonics
        self.add_bias = add_bias

        # Initialize Fourier coefficients (cosine and sine) with scaling for stability.
        # Shape: [2, output_dim, input_dim, num_harmonics]
        self.fourier_coeffs = nn.Parameter(
            torch.randn(2, output_dim, input_dim, num_harmonics)
            / (math.sqrt(input_dim) * math.sqrt(num_harmonics))
        )

        if self.add_bias:
            self.bias = nn.Parameter(torch.zeros(1, output_dim))

    def forward(self, x: torch.Tensor):
        """
        Forward pass of the KAN layer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, output_dim).
        """
        batch_size = x.size(0)
        # Reshape input to (batch_size, input_dim, 1) for harmonic multiplication.
        x = x.view(batch_size, self.input_dim, 1)
        # Create harmonic multipliers (from 1 to num_harmonics).
        k = torch.arange(1, self.num_harmonics + 1, device=x.device).view(
            1, 1, self.num_harmonics
        )
        # Compute cosine and sine components.
        cos_terms = torch.cos(k * x)
        sin_terms = torch.sin(k * x)
        # Perform Fourier expansion using Einstein summation for efficiency.
        y_cos = torch.einsum("bij,oij->bo", cos_terms, self.fourier_coeffs[0])
        y_sin = torch.einsum("bij,oij->bo", sin_terms, self.fourier_coeffs[1])
        y = y_cos + y_sin
        if self.add_bias:
            y = y + self.bias
        return y
def mesh_mlp(inputs, output, hidden, hidden_layers=2, norm=True, activation=nn.ReLU):
    layers = [nn.Linear(inputs, hidden), activation()]
    for _ in range(hidden_layers - 1):
        layers.extend((nn.Linear(hidden, hidden), activation()))
    layers.append(nn.Linear(hidden, output))
    if norm:
        layers.append(nn.LayerNorm(output))
    return nn.Sequential(*layers)


class MeshGraphMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, hidden_layers):
        super().__init__()
        self.model = mesh_mlp(input_dim, output_dim, hidden_dim, hidden_layers, activation=nn.SiLU)

    def forward(self, features):
        return self.model(features)


class MeshPath(nn.Module):
    def __init__(self, node_dim, edge_dim, output_dim, hidden, blocks, node_enc, edge_enc):
        super().__init__()
        self.edge_encoder = mesh_mlp(edge_dim, hidden, edge_enc)
        self.node_encoder = mesh_mlp(node_dim, hidden, node_enc)
        self.node_decoder = mesh_mlp(hidden, output_dim, 128, norm=False)
        self.edges = nn.ModuleList(mesh_mlp(3 * hidden, hidden, hidden) for _ in range(blocks))
        self.nodes = nn.ModuleList(mesh_mlp(2 * hidden, hidden, hidden) for _ in range(blocks))

    def forward(self, nodes, edges, edge_index):
        src, dst = edge_index
        nodes, edges = self.node_encoder(nodes), self.edge_encoder(edges)
        for update_edge, update_node in zip(self.edges, self.nodes):
            edges = edges + update_edge(torch.cat((edges, nodes[src], nodes[dst]), dim=-1))
            aggregated = nodes.new_zeros(nodes.shape).index_add(0, dst, edges)
            nodes = nodes + update_node(torch.cat((aggregated, nodes), dim=-1))
        return nodes


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.profile['seed'])
            self.path = self._create_path()

    @staticmethod
    def _create_path():
        path = MeshPath(4, 3, 2, 128, 15, 128, 128)
        path.node_encoder = KolmogorovArnoldNetwork(4, 128, 5)
        return path

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        nodes, edges, graph = inputs
        return self.path.node_decoder(self.path(nodes, edges, graph))
