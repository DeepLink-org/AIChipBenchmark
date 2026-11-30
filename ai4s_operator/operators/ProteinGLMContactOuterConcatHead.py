"""
ProteinGLMContactOuterConcatHead - residue-pair feature fusion head for
protein contact prediction.

Static source:
  repos/biomap-research__proteinglm-3b-mlm/modeling_proteinglm.py:
  ProteinGLMContactHead.outer_concat and ProteinGLMContactHead.forward

Core operation:
  1. Convert transformer hidden states from [seq, batch, hidden] to
     [batch, seq, hidden].
  2. Broadcast each residue embedding against every other residue.
  3. Concatenate the two residue directions into pair features.
  4. Symmetrize lower-triangular entries and apply a small MLP head.

Notes:
  - This is a static candidate, not yet validated with runtime profiler evidence.
  - The HF config for ProteinGLM-3B uses hidden_size=2560; the sample defaults
    use smaller tensors so the operator can be compiled and profiled cheaply.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def proteinglm_outer_concat(input_features):
    """Build symmetric residue-pair features from sequence hidden states."""
    # [seq, batch, hidden] -> [batch, seq, hidden]
    x = input_features.transpose(0, 1).contiguous()
    batch_size, seq_len, features = x.shape

    x = x.permute(0, 2, 1)
    x_1 = x[:, None, :, :, None].repeat(1, 1, 1, 1, seq_len)
    x_2 = x[:, None, :, None, :].repeat(1, 1, 1, seq_len, 1)
    x = torch.cat((x_1, x_2), dim=1)

    row_idx, col_idx = torch.tril_indices(seq_len, seq_len, -1, device=x.device)
    x[:, :, :, row_idx, col_idx] = x[:, :, :, col_idx, row_idx]

    x = x.permute(0, 3, 4, 2, 1).contiguous()
    return x.view(batch_size, seq_len, seq_len, features * 2)


class Model(nn.Module):
    def __init__(self, hidden_size, inter_hidden_size):
        super().__init__()
        self.layers = nn.ModuleList()
        last_size = hidden_size * 2
        for size in inter_hidden_size:
            self.layers.append(nn.Linear(last_size, size))
            last_size = size

    def forward(self, input_features):
        x = proteinglm_outer_concat(input_features)
        for idx, layer in enumerate(self.layers):
            if idx > 0:
                x = F.gelu(x)
            x = layer(x)
        return x


SEQ_LEN = 16
BATCH = 2
HIDDEN_SIZE = 64
INTER_HIDDEN_SIZE = [32, 1]


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(SEQ_LEN, BATCH, HIDDEN_SIZE, dtype=torch.float32)]


def get_init_inputs():
    return [HIDDEN_SIZE, INTER_HIDDEN_SIZE]
