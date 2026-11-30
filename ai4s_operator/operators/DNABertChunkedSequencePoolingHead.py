"""
DNABertChunkedSequencePoolingHead - long DNA sequence chunk aggregation.

Static source:
  repos/zhihan1996__DNA_bert_6/dnabert_layer.py:DNABertForSequenceClassification

Core operation:
  1. Split DNA sequences longer than 512 tokens into 512-token chunks.
  2. Run the same BERT encoder on every chunk.
  3. Reshape chunk pooled outputs back to the original batch.
  4. Mean-pool chunk-level sequence vectors before classification.

Notes:
  - The source implementation delegates the chunk encoding to BERT and fuses
    the per-chunk pooled outputs with a mean reduction.
  - Static candidate only; runtime fusion/profiling evidence is not included.
"""

import torch
import torch.nn as nn


def dnabert_chunked_sequence_pooling(chunk_pooled_outputs, batch_size):
    hidden = chunk_pooled_outputs.shape[-1]
    return chunk_pooled_outputs.view(batch_size, -1, hidden).mean(dim=1)


class Model(nn.Module):
    def __init__(self, hidden_size=768, num_labels=2, num_chunks=4, dropout_p=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_chunks = num_chunks
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, chunk_pooled_outputs):
        batch_size = chunk_pooled_outputs.shape[0] // self.num_chunks
        pooled = dnabert_chunked_sequence_pooling(chunk_pooled_outputs, batch_size)
        return self.classifier(self.dropout(pooled))


BATCH = 2
NUM_CHUNKS = 4
HIDDEN = 768


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(BATCH * NUM_CHUNKS, HIDDEN)]


def get_init_inputs():
    return [HIDDEN, 2, NUM_CHUNKS, 0.1]
