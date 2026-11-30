"""
EXAONEPathWSIGatedAttentionMIL - WSI patch-feature gated attention MIL aggregation.

From: repos/LGAI-EXAONE__EXAONE-Path-EGFR/networks/aggregator.py:GatedAttention, Aggregator

Core operation:
  1. Project pathology patch embeddings to the MIL hidden dimension.
  2. Build gated attention scores with tanh and sigmoid branches.
  3. Mask, softmax over patches, then batch-matmul attention weights with patch features.
  4. Classify the attended slide-level representation.

Notes:
  - Dropout is omitted for deterministic standalone validation.
  - The source default feature path uses 768-dim patch embeddings and 512-dim MIL hidden states.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def exaonepath_wsi_gated_attention_mil(
    patch_features,
    mask,
    fc_weight,
    fc_bias,
    attention_a_weight,
    attention_a_bias,
    attention_b_weight,
    attention_b_bias,
    attention_c_weight,
    attention_c_bias,
    classifier_weight,
    classifier_bias,
):
    h = F.linear(patch_features, fc_weight, fc_bias)
    h = F.relu(h)

    a = torch.tanh(F.linear(h, attention_a_weight, attention_a_bias))
    b = torch.sigmoid(F.linear(h, attention_b_weight, attention_b_bias))
    attention = F.linear(a * b, attention_c_weight, attention_c_bias)

    if mask is not None:
        attention = attention.masked_fill(~mask.unsqueeze(-1), -torch.inf)

    attention = attention.transpose(1, 2)
    attention = F.softmax(attention, dim=2)
    slide_embedding = torch.bmm(attention, h).squeeze(1)
    logits = F.linear(slide_embedding, classifier_weight, classifier_bias)
    return logits, attention.squeeze(1), slide_embedding


class Model(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, gate_dim=384, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.attention_a = nn.Linear(hidden_dim, gate_dim)
        self.attention_b = nn.Linear(hidden_dim, gate_dim)
        self.attention_c = nn.Linear(gate_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, patch_features, mask):
        return exaonepath_wsi_gated_attention_mil(
            patch_features,
            mask,
            self.fc.weight,
            self.fc.bias,
            self.attention_a.weight,
            self.attention_a.bias,
            self.attention_b.weight,
            self.attention_b.bias,
            self.attention_c.weight,
            self.attention_c.bias,
            self.classifier.weight,
            self.classifier.bias,
        )


B = 2
S = 512
D_IN = 768


def get_inputs():
    torch.manual_seed(42)
    patch_features = torch.randn(B, S, D_IN)
    mask = torch.ones(B, S, dtype=torch.bool)
    mask[1, -37:] = False
    return [patch_features, mask]


def get_init_inputs():
    return [D_IN, 512, 384, 2]
