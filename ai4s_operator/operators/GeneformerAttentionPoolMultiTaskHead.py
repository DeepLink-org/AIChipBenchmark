"""
GeneformerAttentionPoolMultiTaskHead - attention pooling plus multi-task heads.

Static source:
  repos/ctheodoris__Geneformer/geneformer/mtl/model.py:AttentionPool,
  GeneformerMultiTask

Core operation:
  1. Score every gene-token hidden state with a learned attention vector.
  2. Softmax over sequence positions and compute a weighted gene-token sum.
  3. Apply dropout and dispatch the fused cell/gene representation to multiple
     task-specific linear heads.

Notes:
  - This sample starts from encoder hidden states rather than running the full
    Geneformer BERT backbone.
  - Static candidate only; runtime fusion/profiling evidence is not included.
"""

import torch
import torch.nn as nn


def geneformer_attention_pool(hidden_states, attention_weight, attention_mask=None):
    scores = hidden_states.matmul(attention_weight)
    if attention_mask is not None:
        scores = scores.masked_fill(~attention_mask[:, :, None].to(torch.bool), torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=1)
    return torch.sum(hidden_states * weights, dim=1)


class Model(nn.Module):
    def __init__(self, hidden_size=512, num_labels=(2, 4, 8), dropout_p=0.1):
        super().__init__()
        self.attention_weight = nn.Parameter(torch.randn(hidden_size, 1))
        nn.init.xavier_uniform_(self.attention_weight)
        self.dropout = nn.Dropout(dropout_p)
        self.heads = nn.ModuleList([nn.Linear(hidden_size, n) for n in num_labels])

    def forward(self, hidden_states, attention_mask=None):
        pooled = geneformer_attention_pool(hidden_states, self.attention_weight, attention_mask)
        pooled = self.dropout(pooled)
        return [head(pooled) for head in self.heads]


BATCH = 2
SEQ_LEN = 256
HIDDEN = 512


def get_inputs():
    torch.manual_seed(42)
    hidden = torch.randn(BATCH, SEQ_LEN, HIDDEN)
    mask = torch.ones(BATCH, SEQ_LEN, dtype=torch.long)
    return [hidden, mask]


def get_init_inputs():
    return [HIDDEN, (2, 4, 8), 0.1]
