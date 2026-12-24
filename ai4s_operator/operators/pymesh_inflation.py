"""
pymesh_inflation operator (PaddleScience geometry.inflation).

Computes area-weighted vertex normals on a 3D surface triangle mesh, extrudes
vertices outward along normals to generate a CFD wall boundary-layer inflation
shell, and evaluates inflated face areas and prism layer cell volumes.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "surface_medium": {
        "num_vertices": 2048,
        "num_faces": 4096,
    },
    "surface_large": {
        "num_vertices": 8192,
        "num_faces": 16384,
    },
}

DEFAULT_PROFILE = "surface_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    return []


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    nv = cfg["num_vertices"]
    nf = cfg["num_faces"]
    raw = torch.randn(nv, 3, generator=gen, dtype=torch.float32)
    vertices = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (
        1.0 + 0.15 * torch.rand(nv, 1, generator=gen, dtype=torch.float32)
    )
    i0 = torch.randint(0, nv, (nf,), generator=gen, dtype=torch.int64)
    o1 = torch.randint(1, 9, (nf,), generator=gen, dtype=torch.int64)
    o2 = torch.randint(9, 21, (nf,), generator=gen, dtype=torch.int64)
    faces = torch.stack([i0, (i0 + o1) % nv, (i0 + o2) % nv], dim=-1)
    thickness = 0.02 + 0.04 * torch.rand(nv, 1, generator=gen, dtype=torch.float32)
    return [vertices, faces, thickness]


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        thickness: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nv = vertices.shape[0]
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        area_vec = 0.5 * torch.cross(v1 - v0, v2 - v0, dim=-1)
        base_areas = torch.sqrt((area_vec * area_vec).sum(dim=-1) + 1e-12)

        # Accumulate area-weighted face normals to incident vertices
        v_normals = vertices.new_zeros((nv, 3))
        v_normals.index_add_(0, faces[:, 0], area_vec)
        v_normals.index_add_(0, faces[:, 1], area_vec)
        v_normals.index_add_(0, faces[:, 2], area_vec)
        v_normals = v_normals / torch.sqrt((v_normals * v_normals).sum(dim=-1, keepdim=True) + 1e-12)

        inflated_vertices = vertices + thickness * v_normals

        iv0 = inflated_vertices[faces[:, 0]]
        iv1 = inflated_vertices[faces[:, 1]]
        iv2 = inflated_vertices[faces[:, 2]]
        inf_area_vec = 0.5 * torch.cross(iv1 - iv0, iv2 - iv0, dim=-1)
        inf_areas = torch.sqrt((inf_area_vec * inf_area_vec).sum(dim=-1) + 1e-12)

        face_thick = (
            thickness[faces[:, 0], 0] + thickness[faces[:, 1], 0] + thickness[faces[:, 2], 0]
        ) / 3.0
        prism_volumes = 0.5 * (base_areas + inf_areas) * face_thick
        return inflated_vertices.contiguous(), inf_areas.contiguous(), prism_volumes.contiguous()
