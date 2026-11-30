"""
PosEGNNEquivariantMessageUpdate - scalar/vector attention message update for
position-based equivariant graph neural networks.

Static source:
  IBM/materials, models/pos_egnn/posegnn/encoder.py:215-318, 319-383
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(src, index, dim_size):
    out_shape = (dim_size,) + src.shape[1:]
    max_per = torch.full(out_shape, -torch.inf, device=src.device, dtype=src.dtype)
    expanded_index = index.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
    max_per.scatter_reduce_(0, expanded_index, src, reduce="amax", include_self=True)
    exp = torch.exp(src - max_per[index])
    denom = torch.zeros_like(max_per)
    denom.scatter_add_(0, expanded_index, exp)
    return exp / denom[index].clamp_min(1e-12)


def posegnn_core(q_i, k_j, val_j, x_j, ten_j, r_ij, r_ij_attn, d_ij, dir_ij, num_edges_expanded, index, edge_attr, edge_update_proj, cutoff, num_heads):
    n_atom_basis = val_j.size(-1) // 3
    head_dim = n_atom_basis // num_heads
    r_ij_attn = r_ij_attn.reshape(-1, num_heads, head_dim)
    attn = (q_i * k_j * r_ij_attn).sum(dim=-1, keepdim=True)
    attn = segment_softmax(attn, index, int(index.max().item()) + 1)
    norm = torch.sqrt(num_edges_expanded.reshape(-1, 1, 1)) / math.sqrt(n_atom_basis)
    attn = attn * norm

    self_attn = attn * val_j.reshape(-1, num_heads, (n_atom_basis * 3) // num_heads)
    sea = self_attn.reshape(-1, 1, n_atom_basis * 3)
    cutoff_weight = 0.5 * (torch.cos(d_ij.reshape(-1, 1, 1) * math.pi / cutoff) + 1.0)
    cutoff_weight = cutoff_weight * (d_ij.reshape(-1, 1, 1) < cutoff).to(d_ij.dtype)
    fused = sea + (r_ij * x_j * cutoff_weight)
    o_s, o_d, o_t = torch.split(fused, n_atom_basis, dim=-1)
    dmu = o_d * dir_ij[..., None] + o_t * ten_j

    # Edge update path: reject source/target vectors along bond direction, dot-product gate, project edge attributes.
    vec_proj_i = (o_d * dir_ij[..., None]).sum(dim=1, keepdim=True)
    vec_proj_j = (o_t * (-dir_ij)[..., None]).sum(dim=1, keepdim=True)
    w1 = o_d - vec_proj_i * dir_ij[..., None]
    w2 = o_t - vec_proj_j * (-dir_ij)[..., None]
    gate = torch.sigmoid((w1 * w2).sum(dim=1))
    edge_delta = edge_update_proj(edge_attr) * gate
    return o_s, dmu, edge_delta


class Model(nn.Module):
    def __init__(self, n_atom_basis=96, num_heads=6, edge_attr_dim=40, cutoff=5.0):
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.num_heads = num_heads
        self.cutoff = cutoff
        self.edge_update_proj = nn.Linear(edge_attr_dim, n_atom_basis)

    def forward(self, q_i, k_j, val_j, x_j, ten_j, r_ij, r_ij_attn, d_ij, dir_ij, num_edges_expanded, index, edge_attr):
        return posegnn_core(
            q_i, k_j, val_j, x_j, ten_j, r_ij, r_ij_attn, d_ij, dir_ij, num_edges_expanded,
            index, edge_attr, self.edge_update_proj, self.cutoff, self.num_heads
        )


def get_inputs():
    torch.manual_seed(42)
    edges, nodes, heads, head_dim = 384, 96, 6, 16
    basis = heads * head_dim
    q_i = torch.randn(edges, heads, head_dim)
    k_j = torch.randn(edges, heads, head_dim)
    val_j = torch.randn(edges, basis * 3)
    x_j = torch.randn(edges, 1, basis * 3)
    ten_j = torch.randn(edges, 3, basis)
    r_ij = torch.randn(edges, 1, basis * 3)
    r_ij_attn = torch.randn(edges, basis)
    d_ij = torch.rand(edges) * 4.5 + 0.1
    dir_ij = F.normalize(torch.randn(edges, 3), dim=-1)
    num_edges_expanded = torch.randint(1, 12, (edges,), dtype=torch.float32)
    index = torch.randint(0, nodes, (edges,), dtype=torch.long)
    edge_attr = torch.randn(edges, 40)
    return [q_i, k_j, val_j, x_j, ten_j, r_ij, r_ij_attn, d_ij, dir_ij, num_edges_expanded, index, edge_attr]


def get_init_inputs():
    return []
