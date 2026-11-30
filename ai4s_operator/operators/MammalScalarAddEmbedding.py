"""
MammalScalarAddEmbedding - Scalar embedding fusion for Mammal model.

From: https://github.com/BiomedSciAI/biomed-multi-alignment mammal/model.py:Mammal._calculate_inputs_embeddings

Core operation:
  1. Token embedding lookup using embedding table
  2. Project scalar values to d_model dimension via Linear layer
  3. Masked add: add projected scalars to embeddings at valid positions
  4. Add external/additional embeddings

Notes:
  - Isolated scalar embedding fusion path, skipping multi-task mode
  - Uses masked addition for scalar conditioning on tokens
  - External embeddings are added unconditionally
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mammal_scalar_add_embedding(input_ids, embedding_table, scalar_values, scalar_valid_mask,
                                projection_weight, projection_bias, add_embeddings=None):
    """Functional core for Mammal scalar add embedding.

    Args:
        input_ids: Token IDs tensor of shape [batch, seq_len]
        embedding_table: Embedding weight tensor of shape [vocab, d_model]
        scalar_values: Scalar values tensor of shape [batch, num_scalars]
        scalar_valid_mask: Validity mask for scalars, shape [batch, seq_len] or broadcastable
        projection_weight: Linear projection weight from [1, d_model] to [d_model]
        projection_bias: Linear projection bias of shape [d_model]
        add_embeddings: Optional additional embeddings to add, shape [batch, seq_len, d_model]

    Returns:
        inputs_embeds: Embedded tensor of shape [batch, seq_len, d_model]
    """
    # Token embedding lookup
    inputs_embeds = F.embedding(input_ids, embedding_table)  # [batch, seq_len, d_model]

    # Project scalars: scalar_values[..., None] -> [batch, num_scalars, 1] -> [batch, num_scalars, d_model]
    # The source uses: project_input_scalars(scalars[..., None]) where Linear(1, d_model)
    projected_scalars = F.linear(scalar_values[..., None], projection_weight, projection_bias)  # [batch, num_scalars, d_model]

    # Apply mask: add projected scalars only at valid positions
    # In source: inputs_embeds[encoder_input_scalars_valid_mask] += projected[encoder_input_scalars_valid_mask]
    # We need to broadcast the mask appropriately. Assuming scalar_valid_mask aligns with input positions.
    # For simplicity, we assume scalar_valid_mask is [batch, seq_len] and we add projected to positions where mask is True.
    # The projected_scalars may need to be broadcast or repeated to match the sequence length.
    # In practice, scalar_values is often a single scalar per batch, so we broadcast across sequence.
    
    # Broadcast projected_scalars to sequence length if needed
    if projected_scalars.shape[1] == 1:
        # Single scalar per batch, broadcast across sequence
        projected_scalars = projected_scalars.expand(-1, inputs_embeds.shape[1], -1)
    
    # Apply mask to add only at valid positions
    # Create a copy to avoid in-place modification
    inputs_embeds = inputs_embeds.clone()
    # Add projected scalars where mask is True
    # Assuming scalar_valid_mask has same shape as input_ids or can be broadcast
    inputs_embeds[scalar_valid_mask] += projected_scalars[scalar_valid_mask]

    # Add external/additional embeddings if provided
    if add_embeddings is not None:
        inputs_embeds += add_embeddings

    return inputs_embeds


class Model(nn.Module):
    def __init__(self, vocab=32128, d_model=768):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model)
        self.project_input_scalars = nn.Linear(1, d_model)

    def forward(self, input_ids, scalar_values, scalar_valid_mask, add_embeddings=None):
        """
        Args:
            input_ids: Token IDs tensor [batch, seq_len]
            scalar_values: Scalar values [batch, num_scalars] (typically [batch, 1])
            scalar_valid_mask: Validity mask [batch, seq_len] (bool tensor)
            add_embeddings: Optional additional embeddings [batch, seq_len, d_model]

        Returns:
            inputs_embeds: Embedded tensor [batch, seq_len, d_model]
        """
        return mammal_scalar_add_embedding(
            input_ids,
            self.embedding.weight,
            scalar_values,
            scalar_valid_mask,
            self.project_input_scalars.weight,
            self.project_input_scalars.bias,
            add_embeddings,
        )


def get_inputs():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    return [
        torch.randint(0, 32128, (batch_size, seq_len)),  # input_ids
        torch.randn(batch_size, 1),  # scalar_values
        torch.randint(0, 2, (batch_size, seq_len)).bool(),  # scalar_valid_mask
        None,  # add_embeddings
    ]


def get_init_inputs():
    return [32128, 768]