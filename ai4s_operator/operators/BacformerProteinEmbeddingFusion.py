"""
BacformerProteinEmbeddingFusion - combine pooled protein embeddings with special
token and token-type embeddings before genome-level transformer layers.

Static source:
  repos/macwiatrak__bacformer-masked-complete-genomes/modeling_bacformer.py:
  BacformerProteinEmbeddings.forward

Core operation:
  1. Project per-protein ESM embeddings to Bacformer hidden size.
  2. Replace non-protein special positions with learned special-token vectors.
  3. Add token-type embeddings and apply LayerNorm.

Notes:
  - Static candidate only; not yet validated with runtime profiler evidence.
  - Uses source config dimensions: hidden_size=480, prot_emb_token_id=4,
    max_token_type_embeddings=1000, num_special_tokens=6.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def bacformer_protein_embedding_fusion(
    protein_embeddings,
    special_tokens_mask,
    token_type_ids,
    linear_weight,
    linear_bias,
    special_token_weight,
    token_type_weight,
    layer_norm_weight,
    layer_norm_bias,
    prot_emb_token_id,
    layer_norm_eps,
):
    dim = protein_embeddings.size(-1)
    projected = F.linear(protein_embeddings, linear_weight, linear_bias)
    special = F.embedding(special_tokens_mask, special_token_weight)
    fused = torch.where(
        special_tokens_mask.unsqueeze(-1).expand(-1, -1, dim) == prot_emb_token_id,
        projected,
        special,
    )
    if token_type_ids is not None:
        fused = fused + F.embedding(token_type_ids, token_type_weight)
    return F.layer_norm(fused, (dim,), layer_norm_weight, layer_norm_bias, layer_norm_eps)


class Model(nn.Module):
    def __init__(
        self,
        hidden_size=480,
        max_token_type_embeddings=1000,
        num_special_tokens=6,
        prot_emb_token_id=4,
        layer_norm_eps=1e-12,
    ):
        super().__init__()
        self.prot_emb_token_id = prot_emb_token_id
        self.layer_norm_eps = layer_norm_eps
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.special_tokens = nn.Embedding(num_special_tokens, hidden_size)
        self.token_types = nn.Embedding(max_token_type_embeddings + 1, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, protein_embeddings, special_tokens_mask, token_type_ids):
        return bacformer_protein_embedding_fusion(
            protein_embeddings,
            special_tokens_mask,
            token_type_ids,
            self.linear.weight,
            self.linear.bias,
            self.special_tokens.weight,
            self.token_types.weight,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.prot_emb_token_id,
            self.layer_norm_eps,
        )


BATCH = 2
SEQ_LEN = 512
HIDDEN_SIZE = 480
PROT_EMB_TOKEN_ID = 4


def get_inputs():
    torch.manual_seed(42)
    protein_embeddings = torch.randn(BATCH, SEQ_LEN, HIDDEN_SIZE)
    special_tokens_mask = torch.full((BATCH, SEQ_LEN), PROT_EMB_TOKEN_ID, dtype=torch.long)
    special_tokens_mask[:, 0] = 1
    special_tokens_mask[:, -1] = 2
    token_type_ids = torch.randint(0, 1001, (BATCH, SEQ_LEN), dtype=torch.long)
    return [protein_embeddings, special_tokens_mask, token_type_ids]


def get_init_inputs():
    return [HIDDEN_SIZE, 1000, 6, PROT_EMB_TOKEN_ID, 1e-12]
