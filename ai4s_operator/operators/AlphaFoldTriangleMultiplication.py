"""
AlphaFoldTriangleMultiplication - update a residue-pair edge from two adjacent
edges in the protein pair graph.

Static source:
  github_repos/alphafold/alphafold/model/modules.py:1358-1454

Core operation:
  1. Normalize pair activations and project them to left/right edge features.
  2. Gate the projected edge features.
  3. Contract two edges through a shared residue index to update the third edge.
  4. Normalize, project, and gate the output with the original pair activation.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, pair_channel, intermediate_channel, equation="ikc,jkc->ijc"):
        super().__init__()
        self.equation = equation
        self.norm = nn.LayerNorm(pair_channel)
        self.left_projection = nn.Linear(pair_channel, intermediate_channel)
        self.right_projection = nn.Linear(pair_channel, intermediate_channel)
        self.left_gate = nn.Linear(pair_channel, intermediate_channel)
        self.right_gate = nn.Linear(pair_channel, intermediate_channel)
        self.center_norm = nn.LayerNorm(intermediate_channel)
        self.output_projection = nn.Linear(intermediate_channel, pair_channel)
        self.output_gate = nn.Linear(pair_channel, pair_channel)

    def forward(self, pair_act, pair_mask):
        mask = pair_mask.unsqueeze(-1).to(dtype=pair_act.dtype)
        act = self.norm(pair_act)
        left = self.left_projection(act) * torch.sigmoid(self.left_gate(act)) * mask
        right = self.right_projection(act) * torch.sigmoid(self.right_gate(act)) * mask
        out = torch.einsum(self.equation, left, right)
        out = self.output_projection(self.center_norm(out))
        return out * torch.sigmoid(self.output_gate(pair_act))


N_RES = 32
PAIR_CHANNEL = 128
INTERMEDIATE_CHANNEL = 64


def get_inputs():
    torch.manual_seed(42)
    pair = torch.randn(N_RES, N_RES, PAIR_CHANNEL, dtype=torch.float32)
    mask = torch.ones(N_RES, N_RES, dtype=torch.float32)
    return [pair, mask]


def get_init_inputs():
    return [PAIR_CHANNEL, INTERMEDIATE_CHANNEL, "ikc,jkc->ijc"]
