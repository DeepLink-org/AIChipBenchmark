"""
DNABERT2AlibiUnpadAttention - ALiBi self-attention used by DNABERT-2/DNABERT-S.

Static source:
  repos/zhihan1996__DNABERT-2-117M/bert_layers.py:BertEmbeddings,
  BertUnpadSelfAttention, BertUnpadAttention
  repos/zhihan1996__DNABERT-S/bert_layers.py:same remote-code path

Core operation:
  1. Build token embeddings without position embeddings because ALiBi supplies
     distance bias directly to attention logits.
  2. Project unpadded token hidden states to packed QKV.
  3. Add ALiBi bias to scaled dot-product attention logits.
  4. Mask padded keys, softmax, aggregate V, and project back to hidden size.

Notes:
  - This standalone sample keeps padded tensors for portability. The source
    implementation pads/unpads around the attention kernel to reduce work on
    masked tokens.
  - Static candidate only; runtime fusion/profiling evidence is not included.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def dnabert2_alibi_unpad_attention(
    hidden_states,
    attention_mask,
    alibi_bias,
    qkv_weight,
    qkv_bias,
    out_weight,
    out_bias,
    num_heads,
    dropout_p=0.0,
    training=False,
):
    batch, seq_len, hidden = hidden_states.shape
    head_dim = hidden // num_heads
    qkv = F.linear(hidden_states, qkv_weight, qkv_bias)
    qkv = qkv.view(batch, seq_len, 3, num_heads, head_dim)
    q = qkv[:, :, 0].permute(0, 2, 1, 3)
    k = qkv[:, :, 1].permute(0, 2, 3, 1)
    v = qkv[:, :, 2].permute(0, 2, 1, 3)

    scores = torch.matmul(q, k) / math.sqrt(head_dim)
    scores = scores + alibi_bias[:, :, :seq_len, :seq_len]
    key_mask = attention_mask[:, None, None, :seq_len].to(torch.bool)
    scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    probs = F.dropout(probs, p=dropout_p, training=training)
    context = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(batch, seq_len, hidden)

    query_mask = attention_mask[:, :seq_len, None].to(context.dtype)
    context = context * query_mask
    return F.linear(context, out_weight, out_bias)


class Model(nn.Module):
    def __init__(self, hidden_size=768, num_heads=12, seq_len=512, dropout_p=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.dropout_p = dropout_p
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states, attention_mask, alibi_bias):
        return dnabert2_alibi_unpad_attention(
            hidden_states,
            attention_mask,
            alibi_bias,
            self.qkv.weight,
            self.qkv.bias,
            self.out.weight,
            self.out.bias,
            self.num_heads,
            self.dropout_p,
            self.training,
        )


BATCH = 2
SEQ_LEN = 512
HIDDEN = 768
HEADS = 12


def get_inputs():
    torch.manual_seed(42)
    hidden = torch.randn(BATCH, SEQ_LEN, HIDDEN)
    mask = torch.ones(BATCH, SEQ_LEN, dtype=torch.long)
    slopes = torch.arange(HEADS, dtype=torch.float32).view(1, HEADS, 1, 1) + 1.0
    distance = torch.arange(SEQ_LEN, dtype=torch.float32).view(1, 1, 1, SEQ_LEN)
    alibi = -distance / slopes
    return [hidden, mask, alibi.expand(BATCH, -1, SEQ_LEN, -1).contiguous()]


def get_init_inputs():
    return [HIDDEN, HEADS, SEQ_LEN, 0.1]
