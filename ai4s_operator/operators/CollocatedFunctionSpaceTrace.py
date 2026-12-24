"""
CollocatedFunctionSpaceTrace operator (Warp fem).

Finite-element boundary/interface trace operator for Discontinuous Galerkin (DG)
and boundary flux integration: restricts collocated nodal degrees of freedom on
inner and outer adjacent elements onto shared facet quadrature points, computes
facet averages {{u}}, jumps [[u]], and Lax-Friedrichs numerical normal fluxes,
and scatters integrated facet residuals back to element DOFs.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "dg_facets_medium": {
        "num_dofs": 4096,
        "num_facets": 2048,
        "facet_nodes": 4,
        "quad_points": 4,
        "num_components": 4,
        "penalty": 0.5,
    },
    "dg_facets_large": {
        "num_dofs": 16384,
        "num_facets": 8192,
        "facet_nodes": 4,
        "quad_points": 4,
        "num_components": 8,
        "penalty": 0.5,
    },
}

DEFAULT_PROFILE = "dg_facets_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    cfg = get_profile(profile_name)
    return [cfg["facet_nodes"], cfg["quad_points"], cfg["penalty"]]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    nd = cfg["num_dofs"]
    nf = cfg["num_facets"]
    kn = cfg["facet_nodes"]
    nc = cfg["num_components"]

    u_dof = torch.randn(nd, nc, generator=gen, dtype=torch.float32)
    inner_dofs = torch.randint(0, nd, (nf, kn), generator=gen, dtype=torch.int64)
    outer_dofs = torch.randint(0, nd, (nf, kn), generator=gen, dtype=torch.int64)
    facet_normals = torch.randn(nf, 3, generator=gen, dtype=torch.float32)
    facet_normals = facet_normals / facet_normals.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    facet_measure = 0.2 + 0.8 * torch.rand(nf, generator=gen, dtype=torch.float32)
    adv_vel = torch.randn(nf, 3, generator=gen, dtype=torch.float32)
    return [u_dof, inner_dofs, outer_dofs, facet_normals, facet_measure, adv_vel]


class Model(nn.Module):
    def __init__(self, facet_nodes: int = 4, quad_points: int = 4, penalty: float = 0.5) -> None:
        super().__init__()
        self.facet_nodes = int(facet_nodes)
        self.quad_points = int(quad_points)
        self.penalty = float(penalty)

        # Bilinear Q1 shape functions evaluated at 2x2 Gauss-Legendre points on [-1, 1]^2
        g = 1.0 / (3.0**0.5)
        xi = torch.tensor([-g, g, g, -g], dtype=torch.float32)[: self.quad_points]
        eta = torch.tensor([-g, -g, g, g], dtype=torch.float32)[: self.quad_points]
        phi = torch.stack(
            [
                0.25 * (1.0 - xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 + eta),
                0.25 * (1.0 - xi) * (1.0 + eta),
            ],
            dim=-1,
        )[:, : self.facet_nodes]
        qw = torch.full((self.quad_points,), 1.0 / self.quad_points, dtype=torch.float32)
        self.register_buffer("phi", phi)
        self.register_buffer("quad_weights", qw)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        u_dof: torch.Tensor,
        inner_dofs: torch.Tensor,
        outer_dofs: torch.Tensor,
        facet_normals: torch.Tensor,
        facet_measure: torch.Tensor,
        adv_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.phi.to(dtype=u_dof.dtype)  # (Q, K)
        qw = self.quad_weights.to(dtype=u_dof.dtype)  # (Q,)

        u_in_nodes = u_dof[inner_dofs]  # (F, K, C)
        u_out_nodes = u_dof[outer_dofs]  # (F, K, C)

        # Restrict nodal DOFs to facet quadrature traces
        u_in_q = torch.einsum("qk,fkc->fqc", phi, u_in_nodes)
        u_out_q = torch.einsum("qk,fkc->fqc", phi, u_out_nodes)

        u_avg = 0.5 * (u_in_q + u_out_q)
        u_jump = u_in_q - u_out_q

        vn = (adv_vel * facet_normals).sum(dim=-1)  # (F,)
        alpha = self.penalty * torch.sqrt(vn * vn + 1e-8)
        flux_q = vn.view(-1, 1, 1) * u_avg + alpha.view(-1, 1, 1) * u_jump  # (F, Q, C)

        # Integrate numerical flux against test basis functions and scatter back to DOFs
        jw = facet_measure.unsqueeze(-1) * qw.unsqueeze(0)  # (F, Q)
        elem_res = torch.einsum("fq,qk,fqc->fkc", jw, phi, flux_q)  # (F, K, C)

        dof_residual = u_dof.new_zeros(u_dof.shape)
        flat_res = elem_res.reshape(-1, u_dof.shape[-1])
        dof_residual.index_add_(0, inner_dofs.reshape(-1), flat_res)
        dof_residual.index_add_(0, outer_dofs.reshape(-1), -flat_res)
        return flux_q.contiguous(), dof_residual.contiguous()
