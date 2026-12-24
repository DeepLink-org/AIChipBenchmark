"""
MeshPoissonDiskSample operator (PhysicsNeMo nn.functional.geometry.mesh_poisson_disk_sample).

Performs area-weighted random candidate point sampling on a 3D triangle mesh
followed by fixed-round parallel priority Poisson-disk rejection so surviving
surface points satisfy a minimum pairwise Euclidean separation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "surface_medium": {
        "num_vertices": 512,
        "num_faces": 960,
        "num_candidates": 512,
        "min_distance": 0.18,
        "num_rounds": 6,
    },
    "surface_large": {
        "num_vertices": 1024,
        "num_faces": 1920,
        "num_candidates": 1024,
        "min_distance": 0.14,
        "num_rounds": 8,
    },
}

DEFAULT_PROFILE = "surface_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["min_distance"], cfg["num_rounds"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    # Vertices scattered on a deformed sphere surface
    raw = torch.randn(cfg["num_vertices"], 3, generator=gen, dtype=torch.float32)
    radii = 1.0 + 0.2 * torch.rand(cfg["num_vertices"], 1, generator=gen, dtype=torch.float32)
    vertices = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6) * radii

    # Build deterministic triangle connectivity
    i0 = torch.randint(0, cfg["num_vertices"], (cfg["num_faces"],), generator=gen, dtype=torch.int64)
    o1 = torch.randint(1, 7, (cfg["num_faces"],), generator=gen, dtype=torch.int64)
    o2 = torch.randint(7, 15, (cfg["num_faces"],), generator=gen, dtype=torch.int64)
    faces = torch.stack(
        [i0, (i0 + o1) % cfg["num_vertices"], (i0 + o2) % cfg["num_vertices"]],
        dim=-1,
    )

    u_face = torch.rand(cfg["num_candidates"], generator=gen, dtype=torch.float32) * 0.999
    u1 = torch.rand(cfg["num_candidates"], generator=gen, dtype=torch.float32)
    u2 = torch.rand(cfg["num_candidates"], generator=gen, dtype=torch.float32)
    return [vertices, faces, u_face, u1, u2]


class Model(nn.Module):
    def __init__(self, min_distance: float = 0.18, num_rounds: int = 6) -> None:
        super().__init__()
        self.min_distance = float(min_distance)
        self.num_rounds = int(num_rounds)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        u_face: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]

        e1 = v1 - v0
        e2 = v2 - v0
        cross = torch.cross(e1, e2, dim=-1)
        cross_norm = torch.sqrt((cross * cross).sum(dim=-1) + 1e-12)
        areas = 0.5 * cross_norm
        face_normals = cross / cross_norm.unsqueeze(-1)

        total_area = areas.sum().clamp_min(1e-12)
        cdf = torch.cumsum(areas / total_area, dim=0)
        cdf_safe = cdf / cdf[-1].clamp_min(1e-12)

        face_idx = torch.searchsorted(cdf_safe, u_face).clamp(0, faces.shape[0] - 1)

        s = torch.sqrt(u1.clamp_min(1e-12))
        b0 = (1.0 - s).unsqueeze(-1)
        b1 = (s * (1.0 - u2)).unsqueeze(-1)
        b2 = (s * u2).unsqueeze(-1)

        pts = b0 * v0[face_idx] + b1 * v1[face_idx] + b2 * v2[face_idx]
        cand_normals = face_normals[face_idx]

        # Fixed-round parallel priority Poisson-disk thinning (CUDA-graph safe)
        m = pts.shape[0]
        diff = pts.unsqueeze(1) - pts.unsqueeze(0)
        dist_sq = (diff * diff).sum(dim=-1)
        min_dist_sq = self.min_distance * self.min_distance

        idx = torch.arange(m, device=pts.device)
        strict_lower = idx.unsqueeze(1) > idx.unsqueeze(0)
        conflict = (dist_sq < min_dist_sq) & strict_lower

        undecided = torch.ones(m, dtype=torch.bool, device=pts.device)
        accepted = torch.zeros(m, dtype=torch.bool, device=pts.device)

        for _ in range(self.num_rounds):
            # A point is blocked if any earlier undecided point conflicts with it
            blocked = (conflict & undecided.unsqueeze(0)).any(dim=1)
            newly_accepted = undecided & (~blocked)
            accepted = accepted | newly_accepted
            # Suppress any later undecided point conflicting with newly_accepted
            suppressed = (conflict & newly_accepted.unsqueeze(0)).any(dim=1)
            undecided = undecided & (~newly_accepted) & (~suppressed)

        mask = accepted.to(dtype=pts.dtype)
        sampled_pts = (pts * mask.unsqueeze(-1)).contiguous()
        sampled_normals = (cand_normals * mask.unsqueeze(-1)).contiguous()
        return sampled_pts, sampled_normals, mask.contiguous()
