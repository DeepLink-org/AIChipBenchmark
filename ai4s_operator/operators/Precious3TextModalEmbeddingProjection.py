"""
Precious3TextModalEmbeddingProjection - project text-modality embeddings into
the language-model token embedding table.

Static source:
  repos/insilicomedicine__precious3-gpt-multi-modal/precious3_gpt_multi_modal.py:
  Custom_MptModel._process_modalities

Core operation:
  1. Apply Linear -> ReLU -> Linear -> ReLU -> Linear to a modality embedding.
  2. Squeeze the singleton sequence dimension and reduce across modality items.
  3. Replace one token row in the LM embedding table with the projected mean.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The source updates self.wte.weight through set_input_embeddings; this sample
    returns a cloned embedding table to keep the functional core explicit.
  - Uses only torch. This variant models the text pathway with 1536-dimensional
    inputs; the KG pathway is covered by Precious3KGModalEmbeddingProjection.
    d_model is 360 in config.json.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def precious3_modal_embedding_projection(
    modality_emb,
    embedding_table,
    token_id,
    weight0,
    bias0,
    weight1,
    bias1,
    weight2,
    bias2,
):
    """Functional core with explicit tensors.

    modality_emb: [B, N, modality_dim] or [N, modality_dim]
    embedding_table: [vocab_size, d_model]
    token_id: scalar int tensor or Python int
    """
    x = modality_emb.to(dtype=embedding_table.dtype)
    x = F.linear(x, weight0, bias0)
    x = F.relu(x)
    x = F.linear(x, weight1, bias1)
    x = F.relu(x)
    x = F.linear(x, weight2, bias2)

    if x.dim() == 3 and x.size(0) == 1:
        x = x.squeeze(0)
    projected = x.mean(dim=0)

    out_table = embedding_table.clone()
    out_table[token_id] = projected
    return out_table


class Model(nn.Module):
    def __init__(self, modality_dim, d_model, vocab_size, token_id):
        super().__init__()
        self.token_id = token_id
        self.embedding_table = nn.Parameter(torch.randn(vocab_size, d_model))
        self.proj0 = nn.Linear(modality_dim, d_model)
        self.proj1 = nn.Linear(d_model, d_model)
        self.proj2 = nn.Linear(d_model, d_model)

    def forward(self, modality_emb):
        return precious3_modal_embedding_projection(
            modality_emb,
            self.embedding_table,
            self.token_id,
            self.proj0.weight,
            self.proj0.bias,
            self.proj1.weight,
            self.proj1.bias,
            self.proj2.weight,
            self.proj2.bias,
        )


VOCAB_SIZE = 63740
D_MODEL = 360
MODALITY_DIM = 1536
N_MODALITY_ITEMS = 64
TOKEN_ID = 63720


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(1, N_MODALITY_ITEMS, MODALITY_DIM, dtype=torch.bfloat16)]


def get_init_inputs():
    return [MODALITY_DIM, D_MODEL, VOCAB_SIZE, TOKEN_ID]
