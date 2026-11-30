"""MMELONAttentionalViewAggregator - fuse graph, image, and SMILES views.

From: bmfm_sm/core/modules/base_pretrained_model.py:AttentionalViewAggregator

Core operation:
  1. Project graph/image/text embeddings to a common 512-dimensional space.
  2. Normalize views and learn softmax coefficients shared across the batch.
  3. Weight, flatten, down-project, and refine with a three-layer MLP.

The production checkpoint uses input dimensions [512, 512, 768] and the
``coeff_mlp`` branch. This standalone sample uses random parameters and depends
only on torch; numerical equality to the trained checkpoint is not claimed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mmelon_attentional_view_aggregator(
    graph_view,
    image_view,
    smiles_view,
    projection_weights,
    projection_biases,
    score_weight_0,
    score_bias_0,
    score_weight_1,
    down_weight,
    down_bias,
    mlp_weights,
    mlp_biases,
    norm_weights,
    norm_biases,
    eps,
):
    """Functional ``coeff_mlp`` fusion core with explicit tensors."""
    views = (graph_view, image_view, smiles_view)
    projected = [
        F.linear(view, weight, bias)
        for view, weight, bias in zip(views, projection_weights, projection_biases)
    ]
    combined = torch.stack(projected, dim=1)
    normalized = F.normalize(combined, dim=-1)
    scores = F.linear(torch.tanh(F.linear(normalized, score_weight_0, score_bias_0)), score_weight_1)
    weights = torch.softmax(scores.mean(dim=0), dim=0)
    weighted = combined * weights.expand((combined.shape[0],) + weights.shape)
    output = F.linear(weighted.flatten(start_dim=1), down_weight, down_bias)
    for weight, bias, norm_weight, norm_bias in zip(
        mlp_weights, mlp_biases, norm_weights, norm_biases
    ):
        output = F.linear(output, weight, bias)
        output = F.layer_norm(output, (output.shape[-1],), norm_weight, norm_bias, eps)
        output = F.relu(output)
    return output, weights.squeeze(-1)


class Model(nn.Module):
    def __init__(self, graph_dim=512, image_dim=512, smiles_dim=768, hidden_dim=512):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Linear(graph_dim, hidden_dim), nn.Linear(image_dim, hidden_dim), nn.Linear(smiles_dim, hidden_dim)]
        )
        self.score_0 = nn.Linear(hidden_dim, hidden_dim)
        self.score_1 = nn.Linear(hidden_dim, 1, bias=False)
        self.down = nn.Linear(3 * hidden_dim, hidden_dim)
        self.mlp = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(3)])

    def forward(self, graph_view, image_view, smiles_view):
        return mmelon_attentional_view_aggregator(
            graph_view,
            image_view,
            smiles_view,
            [layer.weight for layer in self.projections],
            [layer.bias for layer in self.projections],
            self.score_0.weight,
            self.score_0.bias,
            self.score_1.weight,
            self.down.weight,
            self.down.bias,
            [layer.weight for layer in self.mlp],
            [layer.bias for layer in self.mlp],
            [layer.weight for layer in self.norms],
            [layer.bias for layer in self.norms],
            self.norms[0].eps,
        )


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(1, 512), torch.randn(1, 512), torch.randn(1, 768)]


def get_init_inputs():
    return [512, 512, 768, 512]
