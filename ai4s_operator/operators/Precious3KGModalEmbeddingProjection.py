"""
Precious3KGModalEmbeddingProjection - project KG/gene-modality embeddings into
the Precious3 language-model token embedding table.

From: https://huggingface.co/insilicomedicine/precious3-gpt-multi-modal precious3_gpt_multi_modal.py:Custom_MptModel._process_modalities

Core operation:
  1. Pass modality embedding through projection network: Linear → ReLU → Linear → ReLU → Linear
  2. Squeeze the embedding (remove dimension 1)
  3. Take mean over batch dimension to get a single embedding vector
  4. Update embedding table at specified token positions with this mean vector

Notes:
  - The functional core returns a cloned embedding table (pure function, no in-place modification)
  - In the source, self.wte.weight is updated in-place via set_input_embeddings
  - Projection network has 3 Linear layers with ReLU activations between them
  - This variant models the KG pathway with 128-dimensional modality inputs;
    the text pathway is covered by Precious3TextModalEmbeddingProjection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def precious3_modal_embedding_projection(embedding_table, modality_emb, token_ids,
                                         proj1_weight, proj1_bias,
                                         proj2_weight, proj2_bias,
                                         proj3_weight, proj3_bias):
    """Functional core for Precious3 modal embedding projection.

    Args:
        embedding_table: Current embedding weight tensor [vocab, d_model]
        modality_emb: Modality embedding tensor [batch, modality_dim] (may have extra dim)
        token_ids: Token IDs to update in the embedding table, [num_tokens] or scalar int
        proj1_weight, proj1_bias: First Linear layer [d_model, modality_dim], [d_model]
        proj2_weight, proj2_bias: Second Linear layer [d_model, d_model], [d_model]
        proj3_weight, proj3_bias: Third Linear layer [d_model, d_model], [d_model]

    Returns:
        updated_embedding: Cloned embedding table with updated rows [vocab, d_model]
    """
    # Make a clone to avoid modifying the original
    updated_embedding = embedding_table.clone()

    # Apply projection network: Linear → ReLU → Linear → ReLU → Linear
    # Layer 1
    modality_proj = F.linear(modality_emb, proj1_weight, proj1_bias)  # [batch, d_model]
    modality_proj = F.relu(modality_proj)

    # Layer 2
    modality_proj = F.linear(modality_proj, proj2_weight, proj2_bias)  # [batch, d_model]
    modality_proj = F.relu(modality_proj)

    # Layer 3
    modality_proj = F.linear(modality_proj, proj3_weight, proj3_bias)  # [batch, d_model]

    # Squeeze dimension 1 if present
    if modality_proj.dim() == 2 and modality_proj.shape[1] == 1:
        modality_proj = modality_proj.squeeze(1)  # [batch, d_model] or [d_model]

    # Take mean over batch dimension to get a single embedding vector
    if modality_proj.dim() == 2:
        # If still has batch dim, mean over batch
        embed_vector = torch.mean(modality_proj, dim=0)  # [d_model]
    else:
        embed_vector = modality_proj  # Already [d_model]

    # Update embedding table at token positions
    if isinstance(token_ids, int):
        updated_embedding[token_ids, :] = embed_vector
    else:
        # token_ids is a tensor of indices
        updated_embedding[token_ids, :] = embed_vector

    return updated_embedding


class Model(nn.Module):
    def __init__(self, vocab=63740, d_model=360, modality0_dim=128, modality2_dim=1536):
        super().__init__()
        self.proj1 = nn.Linear(modality0_dim, d_model)
        self.relu1 = nn.ReLU()
        self.proj2 = nn.Linear(d_model, d_model)
        self.relu2 = nn.ReLU()
        self.proj3 = nn.Linear(d_model, d_model)

    def forward(self, embedding_table, modality_emb, token_ids):
        """
        Args:
            embedding_table: Current embedding weight [vocab, d_model]
            modality_emb: Modality embedding [batch, modality_dim]
            token_ids: Token ID(s) to update in embedding table

        Returns:
            updated_embedding: New embedding table with updated rows [vocab, d_model]
        """
        return precious3_modal_embedding_projection(
            embedding_table, modality_emb, token_ids,
            self.proj1.weight, self.proj1.bias,
            self.proj2.weight, self.proj2.bias,
            self.proj3.weight, self.proj3.bias,
        )


def get_inputs():
    torch.manual_seed(42)
    vocab = 63740
    d_model = 360
    batch_size = 1
    return [
        torch.randn(vocab, d_model),  # embedding_table
        torch.randn(batch_size, 128),  # modality_emb (KG, 128 dim)
        torch.tensor([100]),  # token_ids
    ]


def get_init_inputs():
    return [63740, 360, 128, 1536]
