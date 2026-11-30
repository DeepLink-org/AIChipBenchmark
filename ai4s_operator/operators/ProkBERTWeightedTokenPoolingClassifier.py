"""
ProkBERTWeightedTokenPoolingClassifier - learned token weighting for ProkBERT.

Static source:
  repos/neuralbioinfo__prokbert-mini/models.py:
  BertForBinaryClassificationWithPooling

Core operation:
  1. Score each prokaryotic sequence token hidden state with a learned linear
     weighting layer.
  2. Softmax weights over sequence length.
  3. Weighted-sum token states into one sequence representation.
  4. Apply dropout and a binary classifier.

Notes:
  - This sample starts from base-model sequence hidden states rather than
    running the full MegatronBERT backbone.
  - Static candidate only; runtime fusion/profiling evidence is not included.
"""

import torch
import torch.nn as nn


def prokbert_weighted_token_pooling(sequence_output, weighting_weight, weighting_bias, attention_mask=None):
    scores = sequence_output.matmul(weighting_weight.t()) + weighting_bias
    if attention_mask is not None:
        scores = scores.masked_fill(~attention_mask[:, :, None].to(torch.bool), torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=1)
    return torch.sum(weights * sequence_output, dim=1)


class Model(nn.Module):
    def __init__(self, hidden_size=768, dropout_p=0.1):
        super().__init__()
        self.weighting = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, sequence_output, attention_mask=None):
        pooled = prokbert_weighted_token_pooling(
            sequence_output,
            self.weighting.weight,
            self.weighting.bias,
            attention_mask,
        )
        return self.classifier(self.dropout(pooled))


BATCH = 2
SEQ_LEN = 512
HIDDEN = 768


def get_inputs():
    torch.manual_seed(42)
    hidden = torch.randn(BATCH, SEQ_LEN, HIDDEN)
    mask = torch.ones(BATCH, SEQ_LEN, dtype=torch.long)
    return [hidden, mask]


def get_init_inputs():
    return [HIDDEN, 0.1]
