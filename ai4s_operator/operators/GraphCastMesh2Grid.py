"""
GraphCastMesh2Grid operator (PaddleScience arch.graphcast Mesh2GridDecode).

Bipartite message-passing decoder from a multi-mesh icosahedral graph back to a
latitude-longitude atmospheric grid: updates mesh->grid edge features, gathers
messages onto target grid nodes, and applies a residual grid node MLP.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "weather_medium": {
        "num_mesh_nodes": 512,
        "num_grid_nodes": 2048,
        "num_edges": 6144,
        "latent_dim": 128,
    },
    "weather_large": {
        "num_mesh_nodes": 1024,
        "num_grid_nodes": 4096,
        "num_edges": 12288,
        "latent_dim": 192,
    },
}

DEFAULT_PROFILE = "weather_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["latent_dim"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    mesh_feat = torch.randn(cfg["num_mesh_nodes"], cfg["latent_dim"], generator=gen, dtype=torch.float32)
    grid_feat = torch.randn(cfg["num_grid_nodes"], cfg["latent_dim"], generator=gen, dtype=torch.float32)
    edge_feat = torch.randn(cfg["num_edges"], cfg["latent_dim"], generator=gen, dtype=torch.float32)

    edge_src = torch.randint(0, cfg["num_mesh_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    edge_dst = torch.randint(0, cfg["num_grid_nodes"], (cfg["num_edges"],), generator=gen, dtype=torch.int64)
    return [mesh_feat, grid_feat, edge_feat, edge_src, edge_dst]


class _ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc2(self.act(self.fc1(x))))


class Model(nn.Module):
    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.edge_mlp = _ResidualMLP(3 * latent_dim, latent_dim, latent_dim)
        self.grid_node_mlp = _ResidualMLP(2 * latent_dim, latent_dim, latent_dim)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        mesh_feat: torch.Tensor,
        grid_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src_feat = mesh_feat[edge_src]
        dst_feat = grid_feat[edge_dst]

        edge_in = torch.cat([edge_feat, src_feat, dst_feat], dim=-1)
        edge_out = edge_feat + self.edge_mlp(edge_in)

        agg_grid = torch.zeros_like(grid_feat)
        agg_grid.index_add_(0, edge_dst, edge_out)

        grid_in = torch.cat([grid_feat, agg_grid], dim=-1)
        grid_out = grid_feat + self.grid_node_mlp(grid_in)
        return grid_out.contiguous(), edge_out.contiguous()
