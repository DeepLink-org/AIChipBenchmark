"""
SegmentNTContactPredictionHead - attention-map symmetrization, APC correction,
and logistic contact regression for nucleotide segmentation/contact features.

Static source:
  repos/InstaDeepAI__segment_nt/modeling_segment_nt.py:
  symmetrize, average_product_correct, EsmContactPredictionHead.forward

Core operation:
  1. Mask EOS rows/columns and remove EOS/CLS boundaries.
  2. Flatten layer/head attention maps into contact features.
  3. Symmetrize and apply average-product correction.
  4. Apply per-pair logistic regression.

Notes:
  - Static candidate only; not yet validated with runtime profiler evidence.
  - This head is inherited from ESM-style contact prediction and appears in the
    SegmentNT remote-code model for nucleotide sequence analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def symmetrize(x):
    return x + x.transpose(-1, -2)


def average_product_correct(x):
    a1 = x.sum(-1, keepdim=True)
    a2 = x.sum(-2, keepdim=True)
    a12 = x.sum((-1, -2), keepdim=True).clamp_min(torch.finfo(x.dtype).eps)
    return x - (a1 * a2 / a12)


def segment_nt_contact_prediction_head(tokens, attentions, regression_weight, regression_bias, eos_idx):
    eos_mask = tokens.ne(eos_idx).to(attentions.dtype)
    eos_pair_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
    attentions = attentions * eos_pair_mask[:, None, None, :, :]
    attentions = attentions[..., :-1, :-1]
    attentions = attentions[..., 1:, 1:]
    batch, layers, heads, seq_len, _ = attentions.shape
    features = attentions.reshape(batch, layers * heads, seq_len, seq_len)
    features = average_product_correct(symmetrize(features))
    features = features.permute(0, 2, 3, 1)
    logits = F.linear(features, regression_weight, regression_bias).squeeze(-1)
    return torch.sigmoid(logits)


class Model(nn.Module):
    def __init__(self, layers=29, heads=16, eos_idx=2):
        super().__init__()
        self.eos_idx = eos_idx
        self.regression = nn.Linear(layers * heads, 1)

    def forward(self, tokens, attentions):
        return segment_nt_contact_prediction_head(
            tokens,
            attentions,
            self.regression.weight,
            self.regression.bias,
            self.eos_idx,
        )


BATCH = 1
LAYERS = 29
HEADS = 16
SEQ_LEN_WITH_CLS_EOS = 258
EOS_IDX = 2


def get_inputs():
    torch.manual_seed(42)
    tokens = torch.randint(3, 4107, (BATCH, SEQ_LEN_WITH_CLS_EOS), dtype=torch.long)
    tokens[:, 0] = 0
    tokens[:, -1] = EOS_IDX
    attentions = torch.rand(BATCH, LAYERS, HEADS, SEQ_LEN_WITH_CLS_EOS, SEQ_LEN_WITH_CLS_EOS)
    return [tokens, attentions]


def get_init_inputs():
    return [LAYERS, HEADS, EOS_IDX]
