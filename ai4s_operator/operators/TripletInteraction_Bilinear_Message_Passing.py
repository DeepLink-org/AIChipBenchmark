"""
TripletInteraction - triplet-based message passing with bilinear layer for GemNet.

Source: microsoft/mattergen
  mattergen/common/gemnet/layers/interaction_block.py:215-344 (TripletInteraction class)

This is a simplified standalone version for static fusion extraction.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Dense(nn.Module):
    """Simple dense layer with optional activation (no scaling for simplified version)."""
    def __init__(self, in_features, out_features, activation=None, bias=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation  # None, 'swish', etc.

    def forward(self, x):
        x = self.linear(x)
        if self.activation == 'swish':
            return x * torch.sigmoid(x)
        return x


class EfficientInteractionBilinear(nn.Module):
    """
    Efficient bilinear layer for triplet interactions.
    Simplified version: computes b(x, y) = x^T W y where W is 3D weight tensor.
    """
    def __init__(self, emb_size, emb_size_interm, units_out):
        super().__init__()
        self.emb_size = emb_size
        self.emb_size_interm = emb_size_interm
        self.units_out = units_out
        # Weight: (emb_size, emb_size_interm, units_out)
        self.weight = nn.Parameter(torch.randn(emb_size, emb_size_interm, units_out) * 0.02)

    def forward(self, emb, emb_interm, index_ca, index_ragged=None):
        # emb: (num_triplets, emb_size) - cbf3
        # emb_interm: (num_triplets, emb_size_interm) - down-projected edge features
        # index_ca: (num_triplets,) - target edge indices
        
        # Simplified bilinear: for each triplet, compute emb @ weight @ emb_interm.T
        # Using einsum: (t, e_i, e_o) @ (t, e_i) -> (t, e_o)
        # We need to do this more carefully:
        # weight is (e_i, e_i_interm, e_o)
        # emb is (t, e_i), emb_interm is (t, e_i_interm)
        # Result should be (t, e_o)
        
        # einsum: triplet-cbf, cbf-triplet-weight, triplet-edge -> triplet-output
        output = torch.einsum('tc,cbu,tb->tu', emb, self.weight, emb_interm)
        
        # Apply index-based aggregation (scatter/add to edges)
        # In full code, this is done with scatter operations
        return output


class Model(nn.Module):
    """
    Triplet-based message passing block for GemNet.
    
    Processes edge features using radial basis (rbf3) and circular basis (cbf3) 
    representations of triplet (3-body) interactions.
    """

    def __init__(self, emb_size_edge=128, emb_size_trip=64, emb_size_cbf=24, 
                 emb_size_bilinear=96, emb_size_rbf=32, activation='swish'):
        super().__init__()
        self.name = "TripletInteraction"
        
        # Dense transformation of edge features
        self.dense_ba = Dense(emb_size_edge, emb_size_edge, activation=activation, bias=False)
        
        # Radial basis transformation
        self.mlp_rbf = Dense(emb_size_rbf, emb_size_edge, activation=None, bias=False)
        
        # Circular basis bilinear layer
        self.mlp_cbf = EfficientInteractionBilinear(emb_size_cbf, emb_size_trip, emb_size_bilinear)
        
        # Down and up projections
        self.down_projection = Dense(emb_size_edge, emb_size_trip, activation=activation, bias=False)
        self.up_projection_ca = Dense(emb_size_bilinear, emb_size_edge, activation=activation, bias=False)
        self.up_projection_ac = Dense(emb_size_bilinear, emb_size_edge, activation=activation, bias=False)
        
        self.inv_sqrt_2 = 1.0 / math.sqrt(2.0)

    def forward(self, m, rbf3, cbf3, id_swap, id3_ba, id3_ca):
        """
        Forward pass for triplet interaction.
        
        Args:
            m: edge embeddings, shape (n_edges, emb_size_edge)
            rbf3: radial basis for triplets, shape (num_triplets, emb_size_rbf)
            cbf3: circular basis for triplets, shape (num_triplets, emb_size_cbf)
            id_swap: index for swapping a<->c, shape (num_triplets,)
            id3_ba: edge indices for b->a, shape (num_triplets,)
            id3_ca: edge indices for c->a, shape (num_triplets,)
            
        Returns:
            updated edge embeddings, shape (n_edges, emb_size_edge)
        """
        # Dense transformation of edge features
        x_ba = self.dense_ba(m)  # (n_edges, emb_size_edge)
        
        # Transform via radial basis
        rbf_emb = self.mlp_rbf(rbf3)  # (num_triplets, emb_size_edge)
        x_ba_triplet = x_ba[id3_ba] * rbf_emb  # (num_triplets, emb_size_edge)

        # Down-project triplet-specific edge features
        x_ba_trip_triplet = self.down_projection(x_ba_triplet)  # (num_triplets, emb_size_trip)
        
        # Circular basis transformation via bilinear layer
        triplet_msg = self.mlp_cbf(cbf3, x_ba_trip_triplet, id3_ca)  # (num_triplets, emb_size_bilinear)
        
        # Up-project both directions (c->a and a->c)
        x_ca = self.up_projection_ca(triplet_msg)  # (num_triplets, emb_size_edge)
        x_ac = self.up_projection_ac(triplet_msg)  # (num_triplets, emb_size_edge)
        
        # Merge interaction: a<->c direction swap
        x_ac_swapped = x_ac[id_swap]  # (num_triplets, emb_size_edge)
        
        # Average and return
        x3 = (x_ca + x_ac_swapped) * self.inv_sqrt_2
        
        # Scatter back to edges (simplified)
        output = m.new_zeros(m.shape)
        output.index_add_(0, id3_ca, x3)
        
        return output


def get_inputs():
    torch.manual_seed(42)
    n_edges, num_triplets = 256, 768
    m = torch.randn(n_edges, 128)
    rbf3 = torch.randn(num_triplets, 32)
    cbf3 = torch.randn(num_triplets, 24)
    id_swap = torch.arange(num_triplets - 1, -1, -1, dtype=torch.long)
    id3_ba = torch.randint(0, n_edges, (num_triplets,), dtype=torch.long)
    id3_ca = torch.randint(0, n_edges, (num_triplets,), dtype=torch.long)
    return [m, rbf3, cbf3, id_swap, id3_ba, id3_ca]


def get_init_inputs():
    return []
