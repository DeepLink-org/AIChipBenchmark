"""
MaterialDecomposerBuildingBlockHead - map one molecule embedding into multiple
building-block embeddings at several output sizes.

Static source:
  entropy/roberta_zinc_enamine_decomposer
  modeling_decomposer.py:135-193, 195-213, 225-292, 346-378
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_out * 2)
        self.fc2 = nn.Linear(d_out, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(x1) * x2)


class FeedForwardLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, ln_eps: float | None = 1e-12):
        super().__init__()
        self.ff = FeedForward(d_in, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out, eps=ln_eps) if ln_eps else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.ff(x) + self.skip(x))


def decomposer_core(embedding, compression_heads, in_proj, trunk, out_ff, out_layers, comp_sizes, output_sizes, n_output):
    compressed = {size: compression_heads[str(size)](embedding) for size in comp_sizes if size != embedding.size(-1)}
    if embedding.size(-1) in comp_sizes:
        compressed[embedding.size(-1)] = embedding

    hiddens = []
    for size in comp_sizes:
        if size in compressed:
            hiddens.append(in_proj[str(size)](compressed[size]))
    hiddens = torch.stack(hiddens, dim=0)
    hiddens = trunk(hiddens)

    projected = out_ff(hiddens)
    weights = torch.cat([out_layers[str(size)].weight for size in output_sizes], dim=0)
    biases = torch.cat([out_layers[str(size)].bias for size in output_sizes], dim=0)
    outputs = F.linear(projected, weights, biases)

    chunks = []
    cursor = 0
    for size in output_sizes:
        width = size * n_output
        part = outputs[:, :, cursor: cursor + width]
        part = part.view(part.size(0), part.size(1), n_output, size)
        chunks.append(part.permute(1, 0, 2, 3).contiguous())
        cursor += width
    return tuple(chunks)


class Model(nn.Module):
    def __init__(self, input_size=128, comp_sizes=(64, 128), shared_dim=96, output_sizes=(32, 64), n_output=2):
        super().__init__()
        self.comp_sizes = tuple(comp_sizes)
        self.output_sizes = tuple(output_sizes)
        self.n_output = n_output
        self.compression_heads = nn.ModuleDict()
        for size in self.comp_sizes:
            if size == input_size:
                self.compression_heads[str(size)] = nn.Identity()
            else:
                self.compression_heads[str(size)] = nn.Sequential(
                    FeedForwardLayer(input_size, input_size),
                    FeedForwardLayer(input_size, size, ln_eps=None),
                )
        self.in_proj = nn.ModuleDict({str(size): FeedForwardLayer(size, shared_dim) for size in self.comp_sizes})
        self.trunk = nn.Sequential(FeedForwardLayer(shared_dim, shared_dim), FeedForwardLayer(shared_dim, shared_dim))
        self.out_ff = nn.Sequential(FeedForwardLayer(shared_dim, shared_dim), FeedForwardLayer(shared_dim, shared_dim, ln_eps=None))
        self.out_layers = nn.ModuleDict({str(size): nn.Linear(shared_dim, size * n_output) for size in self.output_sizes})

    def forward(self, embedding):
        return decomposer_core(
            embedding,
            self.compression_heads,
            self.in_proj,
            self.trunk,
            self.out_ff,
            self.out_layers,
            self.comp_sizes,
            self.output_sizes,
            self.n_output,
        )


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(32, 128)]


def get_init_inputs():
    return []
