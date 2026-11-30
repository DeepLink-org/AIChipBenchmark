"""
MatterGenGemNetTripletInteraction - radial/circular basis triplet message
fusion for crystal graph edges.

Static source:
  microsoft/mattergen
  mattergen/common/gemnet/layers/interaction_block.py:297-344
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def triplet_core(m, rbf3, cbf3, id_swap, id3_ba, id3_ca, dense_ba, mlp_rbf, down_projection, bilinear_weight, up_ca, up_ac, num_edges):
    x_ba = dense_ba(m)
    rbf_emb = mlp_rbf(rbf3)
    x_ba = x_ba * rbf_emb
    x_ba = down_projection(x_ba)
    triplet_edge = x_ba[id3_ba]
    triplet_basis = cbf3
    triplet_msg = torch.einsum("tc,td,cdo->to", triplet_basis, triplet_edge, bilinear_weight)
    aggregated = torch.zeros(num_edges, triplet_msg.size(-1), device=m.device, dtype=m.dtype)
    aggregated.index_add_(0, id3_ca, triplet_msg)
    x_ca = up_ca(aggregated)
    x_ac = up_ac(aggregated)
    return (x_ca + x_ac[id_swap]) * (1.0 / math.sqrt(2.0))


class Model(nn.Module):
    def __init__(self, emb_size_edge=128, emb_size_trip=64, emb_size_cbf=24, emb_size_bilinear=96, emb_size_rbf=32):
        super().__init__()
        self.dense_ba = nn.Linear(emb_size_edge, emb_size_edge, bias=False)
        self.mlp_rbf = nn.Linear(emb_size_rbf, emb_size_edge, bias=False)
        self.down_projection = nn.Linear(emb_size_edge, emb_size_trip, bias=False)
        self.bilinear_weight = nn.Parameter(torch.randn(emb_size_cbf, emb_size_trip, emb_size_bilinear) * 0.02)
        self.up_ca = nn.Linear(emb_size_bilinear, emb_size_edge, bias=False)
        self.up_ac = nn.Linear(emb_size_bilinear, emb_size_edge, bias=False)

    def forward(self, m, rbf3, cbf3, id_swap, id3_ba, id3_ca):
        return triplet_core(
            m, rbf3, cbf3, id_swap, id3_ba, id3_ca, self.dense_ba, self.mlp_rbf,
            self.down_projection, self.bilinear_weight, self.up_ca, self.up_ac, m.size(0)
        )


def get_inputs():
    torch.manual_seed(42)
    num_edges, num_triplets = 256, 768
    m = torch.randn(num_edges, 128)
    rbf3 = torch.randn(num_edges, 32)
    cbf3 = torch.randn(num_triplets, 24)
    id_swap = torch.arange(num_edges - 1, -1, -1, dtype=torch.long)
    id3_ba = torch.randint(0, num_edges, (num_triplets,), dtype=torch.long)
    id3_ca = torch.randint(0, num_edges, (num_triplets,), dtype=torch.long)
    return [m, rbf3, cbf3, id_swap, id3_ba, id3_ca]


def get_init_inputs():
    return []
