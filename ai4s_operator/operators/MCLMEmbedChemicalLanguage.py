"""
MCLMEmbedChemicalLanguage - Chemical language embedding for mCLM model.

From: https://github.com/blender-nlp/mCLM mCLM/model/utils.py:embed_chemical_language

Core operation:
  1. Create text mask: is_text = (input_ids < text_vocab_size)
  2. Extract text embeddings via text embedding layer (using masked input IDs)
  3. Extract molecule embeddings via molecule embedding layer (using masked input IDs where text positions set to -1)
  4. Combine: text_embeddings * is_text + mol_embeddings * (~is_text)

Notes:
  - This is a conditional embedding selection that switches between text and molecular representations
  - Text positions use the text embedding layer, non-text (molecule) positions use the molecule embedding layer
  - The mask is applied element-wise to select the appropriate embedding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mclm_embed_chemical_language(input_ids, text_vocab_size, embed_text_weight, embed_text_bias,
                                 embed_molecules_weight, embed_molecules_bias):
    """Functional core for mCLM chemical language embedding.

    Args:
        input_ids: Input token IDs [batch, seq_len]
        text_vocab_size: Size of text vocabulary (molecules have IDs >= text_vocab_size)
        embed_text_weight: Text embedding weight [text_vocab_size, hidden]
        embed_text_bias: Text embedding bias (optional) [hidden]
        embed_molecules_weight: Molecule embedding weight [mol_vocab, hidden]
        embed_molecules_bias: Molecule embedding bias (optional) [hidden]

    Returns:
        inputs_embeds: Combined embedding tensor [batch, seq_len, hidden]
    """
    # Create text mask: True for text tokens (IDs < text_vocab_size)
    is_text = input_ids < text_vocab_size  # [batch, seq_len]

    # Text processing: set non-text positions to 0 (will be masked out)
    text_input_ids = input_ids * is_text  # Non-text positions become 0
    # Text embedding lookup
    text_embeddings = F.embedding(text_input_ids, embed_text_weight, padding_idx=0)  # [batch, seq_len, hidden]
    if embed_text_bias is not None:
        text_embeddings += embed_text_bias

    # Molecule processing: clone input IDs, remap molecule tokens from the unified
    # id space (id >= text_vocab_size) into the molecule table index space
    # [0, mol_vocab_size), and set text positions to a VALID padding index.
    # Using -1 (as the original code did) is out of bounds on CUDA because
    # F.embedding does not auto-wrap negative indices -> device-side assert.
    mol_input_ids = input_ids.clone()
    mol_input_ids[~is_text] -= text_vocab_size  # molecule id -> local table index
    # Pick a valid pad row within [0, mol_vocab_size); the pad row is zeroed by
    # padding_idx below, and text-position molecule contributions are also
    # masked out by (~is_text) in the final combine, so semantics are preserved.
    mol_pad_idx = embed_molecules_weight.shape[0] - 1
    mol_input_ids[is_text] = mol_pad_idx  # valid pad index for text positions
    # Molecule embedding lookup
    mol_embeddings = F.embedding(mol_input_ids, embed_molecules_weight, padding_idx=mol_pad_idx)  # [batch, seq_len, hidden]
    if embed_molecules_bias is not None:
        mol_embeddings += embed_molecules_bias

    # Combine: text_embeddings * is_text + mol_embeddings * (~is_text)
    # is_text[..., None] expands mask to [batch, seq_len, 1] for broadcasting
    inputs_embeds = text_embeddings * is_text[..., None] + mol_embeddings * (~is_text[..., None])

    return inputs_embeds


class Model(nn.Module):
    def __init__(self, text_vocab_size=151936, mol_vocab_size=4096, hidden=2048):
        super().__init__()
        self.embed_text = nn.Embedding(text_vocab_size, hidden)
        self.embed_molecules = nn.Embedding(mol_vocab_size, hidden)

    def forward(self, input_ids):
        """
        Args:
            input_ids: Input token IDs [batch, seq_len], where text tokens have IDs < text_vocab_size
                       and molecule tokens have IDs >= text_vocab_size

        Returns:
            inputs_embeds: Combined embedding tensor [batch, seq_len, hidden]
        """
        return mclm_embed_chemical_language(
            input_ids,
            self.embed_text.num_embeddings,
            self.embed_text.weight,
            self.embed_text.bias if hasattr(self.embed_text, 'bias') else None,
            self.embed_molecules.weight,
            self.embed_molecules.bias if hasattr(self.embed_molecules, 'bias') else None,
        )


def get_inputs():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    text_vocab_size = 151936
    mol_vocab_size = 4096
    # Create mixed input: some text tokens (below text_vocab_size) and some molecule tokens (above)
    input_ids = torch.randint(0, text_vocab_size + mol_vocab_size, (batch_size, seq_len))
    # Ensure some molecule tokens exist
    input_ids[0, 0] = text_vocab_size + 5
    input_ids[1, 3] = text_vocab_size + 10
    return [input_ids]


def get_init_inputs():
    return [151936, 4096, 2048]