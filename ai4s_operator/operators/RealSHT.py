import torch
import torch.nn as nn
from torch import Tensor


def _pad_dim_right(
    x: Tensor,
    dim: int,
    target_size: int,
    value: float = 0.0,
) -> Tensor:
    ndim = x.ndim
    dim = dim if dim >= 0 else ndim + dim
    pad_amount = target_size - x.shape[dim]
    pad_spec = [0] * (2 * ndim)
    pad_spec[(ndim - 1 - dim) * 2 + 1] = pad_amount
    return torch.nn.functional.pad(x, tuple(pad_spec), value=value)


def rfft(
    x: Tensor,
    nmodes: int | None = None,
    dim: int = -1,
    **kwargs,
) -> Tensor:
    if "n" in kwargs:
        raise ValueError("The 'n' argument is not allowed. Use 'nmodes' instead.")

    x = torch.fft.rfft(x, dim=dim, **kwargs)

    if nmodes is not None and nmodes > x.shape[dim]:
        x = _pad_dim_right(x, dim, nmodes, value=0.0)
    elif nmodes is not None and nmodes < x.shape[dim]:
        x = x.narrow(dim, 0, nmodes)

    return x


def legendre_values(n: int, x: Tensor) -> tuple[Tensor, Tensor]:
    p0 = torch.ones_like(x)
    if n == 0:
        return p0, torch.zeros_like(x)

    p1 = x
    if n == 1:
        return p1, p0

    prev = p0
    curr = p1
    for k in range(2, n + 1):
        next_p = ((2 * k - 1) * x * curr - (k - 1) * prev) / k
        prev, curr = curr, next_p
    return curr, prev


def legendre_gauss_weights(
    n: int,
    a: float = -1.0,
    b: float = 1.0,
) -> tuple[Tensor, Tensor]:
    i = torch.arange(1, n, dtype=torch.float64)
    beta = i / torch.sqrt(4 * i * i - 1)
    jacobi = torch.zeros((n, n), dtype=torch.float64)
    jacobi.diagonal(1).copy_(beta)
    jacobi.diagonal(-1).copy_(beta)

    nodes = torch.linalg.eigvalsh(jacobi)
    pn, pnm1 = legendre_values(n, nodes)
    dpn = n * (nodes * pn - pnm1) / (nodes.square() - 1.0)
    nodes = nodes - pn / dpn

    pn, pnm1 = legendre_values(n, nodes)
    dpn = n * (nodes * pn - pnm1) / (nodes.square() - 1.0)
    fm = pnm1 / pnm1.abs().max()
    df = dpn / dpn.abs().max()
    weights = 1.0 / (fm * df)

    weights = (weights + weights.flip(0)) / 2.0
    nodes = (nodes - nodes.flip(0)) / 2.0
    weights = weights * (2.0 / weights.sum())

    nodes = (b - a) * 0.5 * nodes + (b + a) * 0.5
    weights = weights * (b - a) * 0.5
    return nodes, weights


def precompute_legpoly(
    mmax: int,
    lmax: int,
    t: Tensor,
    norm: str = "ortho",
    inverse: bool = False,
    csphase: bool = True,
) -> Tensor:
    x = torch.cos(t)
    nmax = max(mmax, lmax)
    vdm = torch.zeros((nmax, nmax, len(x)), dtype=torch.float64, device=x.device)

    norm_factor = 1.0 if norm == "ortho" else torch.sqrt(x.new_tensor(4.0 * torch.pi))
    norm_factor = 1.0 / norm_factor if inverse else norm_factor
    vdm[0, 0, :] = norm_factor / torch.sqrt(x.new_tensor(4.0 * torch.pi))

    for ell in range(1, nmax):
        vdm[ell - 1, ell, :] = torch.sqrt(x.new_tensor(2.0 * ell + 1.0)) * x * vdm[
            ell - 1,
            ell - 1,
            :,
        ]
        vdm[ell, ell, :] = torch.sqrt(
            (2 * ell + 1) * (1 + x) * (1 - x) / 2 / ell
        ) * vdm[ell - 1, ell - 1, :]

    for ell in range(2, nmax):
        for m in range(0, ell - 1):
            vdm[m, ell, :] = (
                x
                * torch.sqrt(
                    x.new_tensor((2 * ell - 1) / (ell - m) * (2 * ell + 1) / (ell + m))
                )
                * vdm[m, ell - 1, :]
                - torch.sqrt(
                    x.new_tensor(
                        (ell + m - 1)
                        / (ell - m)
                        * (2 * ell + 1)
                        / (2 * ell - 3)
                        * (ell - m - 1)
                        / (ell + m)
                    )
                )
                * vdm[m, ell - 2, :]
            )

    if norm == "schmidt":
        for ell in range(0, nmax):
            factor = torch.sqrt(x.new_tensor(2.0 * ell + 1.0))
            if inverse:
                vdm[:, ell, :] = vdm[:, ell, :] * factor
            else:
                vdm[:, ell, :] = vdm[:, ell, :] / factor

    vdm = vdm[:mmax, :lmax]

    if csphase:
        for m in range(1, mmax, 2):
            vdm[m] *= -1

    return vdm


class Model(nn.Module):
    """Forward real-valued spherical harmonic transform."""

    def __init__(
        self,
        nlat: int,
        nlon: int,
        lmax: int | None = None,
        mmax: int | None = None,
        grid: str = "lobatto",
        norm: str = "ortho",
        csphase: bool = True,
    ) -> None:
        super().__init__()

        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.norm = norm
        self.csphase = csphase

        if self.grid != "legendre-gauss":
            raise NotImplementedError("This standalone model only supports legendre-gauss.")

        cost, w = legendre_gauss_weights(nlat, -1.0, 1.0)
        self.lmax = lmax or self.nlat
        self.mmax = mmax or self.nlon // 2 + 1

        tq = torch.flip(torch.arccos(cost), dims=(0,))
        pct = precompute_legpoly(
            self.mmax,
            self.lmax,
            tq,
            norm=self.norm,
            csphase=self.csphase,
        )
        weights = torch.einsum("mlk,k->mlk", pct, w)
        # Keep the FP64 precomputation: forward() casts to the input dtype, so a
        # hardcoded .float() here would degrade the FP64 golden reference.
        self.weights = weights

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[-2] == self.nlat
        assert x.shape[-1] == self.nlon

        with torch.autocast("cuda", enabled=False):
            # Do not force float32: the output dtype must follow the input so the
            # runner can build an FP64 CPU reference (a .float() here yields
            # complex64 and the golden stage rejects it as a narrowed output).
            x = 2.0 * torch.pi * rfft(
                x,
                nmodes=self.mmax,
                dim=-1,
                norm="forward",
            )

            x = x.transpose(-2, -1).contiguous()
            x = torch.view_as_real(x)

            out_shape = list(x.size())
            out_shape[-3] = self.lmax
            out_shape[-2] = self.mmax
            xout = torch.zeros(out_shape, dtype=x.dtype, device=x.device)

            weights = self.weights.to(device=x.device, dtype=x.dtype)
            xout[..., 0] = torch.einsum(
                "...mk,mlk->...lm",
                x[..., : self.mmax, :, 0],
                weights,
            )
            xout[..., 1] = torch.einsum(
                "...mk,mlk->...lm",
                x[..., : self.mmax, :, 1],
                weights,
            )
            x = torch.view_as_complex(xout)

        return x


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
CHANNELS = 384
NLAT = 180
NLON = 360
LMAX = 180
MMAX = 181
GRID = "legendre-gauss"
NORM = "ortho"
CSPHASE = True



PROFILES = {
    "default-small": {'CHANNELS': 16, 'NLAT': 32, 'NLON': 64, 'LMAX': 32, 'MMAX': 32},
    "source-shape": {'CHANNELS': CHANNELS, 'NLAT': NLAT, 'NLON': NLON, 'LMAX': LMAX, 'MMAX': MMAX},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    CHANNELS = profile['CHANNELS']
    NLAT = profile['NLAT']
    NLON = profile['NLON']
    torch.manual_seed(42)
    x = torch.randn(B, CHANNELS, NLAT, NLON, dtype=torch.float32)
    return [x]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    NLAT = profile['NLAT']
    NLON = profile['NLON']
    LMAX = profile['LMAX']
    MMAX = profile['MMAX']
    return [NLAT, NLON, LMAX, MMAX, GRID, NORM, CSPHASE]
