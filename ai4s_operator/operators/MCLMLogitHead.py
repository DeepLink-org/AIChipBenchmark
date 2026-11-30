"""
MCLMLogitHead - mCLM logit head for combined text + molecule vocabulary.

From: https://github.com/blender-nlp/mCLM mCLM/model/utils.py:mclm_logit_head (inference path only)

Core operation:
  1. Compute text logits via language model head: text_logits = lm_head(hidden_states)
  2. Compute molecule logits via dot product: mol_logits = hidden_states @ embed_molecules.T
  3. Concatenate text and mol logits along vocabulary dimension

Notes:
  - Only inference path is extracted (else branch without labels/negative sampling)
  - Training/negative sampling path is skipped
  - The combined vocabulary size = text_vocab_size + mol_vocab_size
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mclm_logit_head(lm_head_weight, lm_head_bias, embed_molecules_weight, hidden_states,
                    text_vocab_size, mol_vocab_size, hidden_dim):
    """Functional core for mCLM logit head (inference path).

    Args:
        lm_head_weight: Language model head weight [text_vocab_size, hidden_dim]
        lm_head_bias: Language model bias [text_vocab_size] (optional)
        embed_molecules_weight: Molecule embedding weight [mol_vocab_size, hidden_dim]
        hidden_states: Hidden states from model [batch, seq_len, hidden_dim]
        text_vocab_size: Size of text vocabulary
        mol_vocab_size: Size of molecule vocabulary
        hidden_dim: Hidden dimension (must match)

    Returns:
        logits: Combined logits tensor [batch, seq_len, text_vocab_size + mol_vocab_size]
    """
    # Compute text logits: text_logits = hidden_states @ lm_head.T + bias
    # lm_head is typically a Linear layer: output = input @ weight.T + bias
    text_logits = F.linear(hidden_states, lm_head_weight, lm_head_bias)  # [batch, seq_len, text_vocab_size]

    # Compute molecule logits: hidden_states @ embed_molecules.T
    # embed_molecules contains embeddings for all molecule tokens [mol_vocab_size, hidden_dim]
    mol_logits = torch.matmul(hidden_states, embed_molecules_weight.t())  # [batch, seq_len, mol_vocab_size]

    # Concatenate text and molecule logits along vocabulary dimension
    logits = torch.cat([text_logits, mol_logits], dim=-1)  # [batch, seq_len, text_vocab_size + mol_vocab_size]

    return logits


class Model(nn.Module):
    def __init__(self, text_vocab_size=151936, mol_vocab_size=4096, hidden_dim=2048):
        super().__init__()
        self.lm_head = nn.Linear(hidden_dim, text_vocab_size, bias=False)
        self.embed_molecules = nn.Embedding(mol_vocab_size, hidden_dim)
        nn.init.xavier_uniform_(self.lm_head.weight)

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: Hidden states from the model [batch, seq_len, hidden_dim]

        Returns:
            logits: Combined logits [batch, seq_len, text_vocab_size + mol_vocab_size]
        """
        return mclm_logit_head(
            self.lm_head.weight,
            self.lm_head.bias if hasattr(self.lm_head, 'bias') else None,
            self.embed_molecules.weight,
            hidden_states,
            self.lm_head.out_features,  # text_vocab_size
            self.embed_molecules.num_embeddings,  # mol_vocab_size
            hidden_dim=self.lm_head.in_features,
        )


def get_inputs():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    hidden_dim = 2048
    return [
        torch.randn(batch_size, seq_len, hidden_dim),  # hidden_states
    ]


def get_init_inputs():
    return [151936, 4096, 2048]