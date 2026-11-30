"""
SmiTedEmbeddingPoolingHead - masked SMILES token embedding pooling, padded CTE
flattening, autoencoder bottleneck, token reconstruction logits, and property head.

Static source:
  ibm-research/materials.smi-ted
  smi-ted/inference/smi_ted_large/load.py:302-333, 365-377, 507-541
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def smited_core(input_ids, mask, tok_emb, encoder_proj, ae_encoder, ae_decoder, lang_head, prop_fc1, prop_fc2, prop_final, max_len):
    x = tok_emb(input_ids)
    x = F.gelu(encoder_proj(x))
    input_mask = mask.unsqueeze(-1).expand_as(x).to(x.dtype)
    masked_embeddings = x * input_mask
    sum_embeddings = torch.sum(masked_embeddings, dim=1)
    sum_mask = torch.clamp(input_mask.sum(dim=1), min=1e-9)
    true_set = sum_embeddings / sum_mask

    pad_len = max_len - masked_embeddings.shape[1]
    token_embeddings = F.pad(masked_embeddings, pad=(0, 0, 0, pad_len), value=0)
    true_cte = token_embeddings.reshape(token_embeddings.size(0), max_len * token_embeddings.size(-1))
    pred_set = ae_encoder(true_cte)
    pred_cte = ae_decoder(pred_set)
    token_logits = lang_head(pred_cte.view(token_embeddings.size(0), max_len, token_embeddings.size(-1)))

    x_out = F.gelu(prop_fc1(pred_set)) + pred_set
    z = F.gelu(prop_fc2(x_out))
    prop = prop_final(z + x_out)
    return true_set, pred_set, token_logits, prop


class Model(nn.Module):
    def __init__(self, vocab_size=512, max_len=64, n_embd=96, n_output=3):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.encoder_proj = nn.Linear(n_embd, n_embd)
        self.ae_encoder = nn.Sequential(nn.Linear(max_len * n_embd, n_embd * 4), nn.GELU(), nn.Linear(n_embd * 4, n_embd))
        self.ae_decoder = nn.Sequential(nn.Linear(n_embd, n_embd * 4), nn.GELU(), nn.Linear(n_embd * 4, max_len * n_embd))
        self.lang_head = nn.Linear(n_embd, vocab_size)
        self.prop_fc1 = nn.Linear(n_embd, n_embd)
        self.prop_fc2 = nn.Linear(n_embd, n_embd)
        self.prop_final = nn.Linear(n_embd, n_output)

    def forward(self, input_ids, mask):
        return smited_core(
            input_ids, mask, self.tok_emb, self.encoder_proj, self.ae_encoder, self.ae_decoder,
            self.lang_head, self.prop_fc1, self.prop_fc2, self.prop_final, self.max_len
        )


def get_inputs():
    torch.manual_seed(42)
    batch, seq_len = 12, 48
    input_ids = torch.randint(0, 512, (batch, seq_len), dtype=torch.long)
    mask = torch.ones(batch, seq_len, dtype=torch.float32)
    mask[:, -5:] = 0
    return [input_ids, mask]


def get_init_inputs():
    return []
