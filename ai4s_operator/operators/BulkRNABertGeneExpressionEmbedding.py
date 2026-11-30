"""
BulkRNABertGeneExpressionEmbedding - gene-expression bin embedding fused with
learned gene identity projection.

Static source:
  repos/InstaDeepAI__BulkRNABert/bulkrnabert.py:263-311

Core operation:
  1. Embed discretized expression bins for each gene.
  2. Embed gene indices and project gene2vec-style 200d vectors to model dim.
  3. Add expression and gene embeddings to produce transformer inputs.

Notes:
  - Static candidate only; not yet validated with runtime profiler evidence.
  - Uses source config dimensions: n_genes=19062, n_expressions_bins=66,
    init_gene_embed_dim=200, embed_dim=256.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def bulkrnabert_gene_expression_embedding(
    input_ids,
    expression_weight,
    gene_weight,
    gene_proj_weight,
    gene_proj_bias,
):
    """Functional core with explicit embedding tables and projection."""
    expression_embedding = F.embedding(input_ids, expression_weight)
    gene_indices = torch.arange(input_ids.size(1), device=input_ids.device)
    gene_embedding = F.embedding(gene_indices, gene_weight)
    gene_embedding = F.linear(gene_embedding, gene_proj_weight, gene_proj_bias)
    return expression_embedding + gene_embedding.unsqueeze(0)


class Model(nn.Module):
    def __init__(self, n_genes=19062, n_expression_bins=66, init_gene_dim=200, embed_dim=256):
        super().__init__()
        self.n_genes = n_genes
        self.expression_embedding = nn.Embedding(n_expression_bins, embed_dim)
        self.gene_embedding = nn.Embedding(n_genes, init_gene_dim)
        self.gene_projection = nn.Linear(init_gene_dim, embed_dim)

    def forward(self, input_ids):
        return bulkrnabert_gene_expression_embedding(
            input_ids,
            self.expression_embedding.weight,
            self.gene_embedding.weight,
            self.gene_projection.weight,
            self.gene_projection.bias,
        )


N_GENES = 19062
N_EXPRESSION_BINS = 66
EMBED_DIM = 256
INIT_GENE_DIM = 200


def get_inputs():
    torch.manual_seed(42)
    return [torch.randint(0, N_EXPRESSION_BINS, (2, N_GENES), dtype=torch.long)]


def get_init_inputs():
    return [N_GENES, N_EXPRESSION_BINS, INIT_GENE_DIM, EMBED_DIM]
