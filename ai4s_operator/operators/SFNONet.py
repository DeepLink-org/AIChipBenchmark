"""SFNONet standalone KernelSwift-style benchmark.

Gauss-Legendre spherical quadrature, low-degree spherical-harmonic filtering, and inverse synthesis.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import numpy as np
from scipy.special import sph_harm_y


PROFILES = {'sphere-12x24': {'n': 12, 'lmax': 5}, 'sphere-24x48': {'n': 24, 'lmax': 9}}
DEFAULT_PROFILE = 'sphere-12x24'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError as error:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from error


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    n = profile["n"]
    return [torch.randn(2, 4, n, 2*n, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        n, lmax = self.profile["n"], self.profile["lmax"]
        nodes, weights = np.polynomial.legendre.leggauss(n)
        theta, phi = np.meshgrid(np.arccos(nodes), np.arange(2*n) * np.pi/n, indexing="ij")
        degrees, basis = [], []
        for degree in range(lmax):
            for order in range(degree + 1):
                harmonic = sph_harm_y(degree, order, theta, phi).reshape(-1)
                scale = 1.0 if order == 0 else 2**0.5
                basis.append(scale * harmonic.real)
                degrees.append(degree)
                if order:
                    basis.append(scale * harmonic.imag)
                    degrees.append(degree)
        self.register_buffer("basis", torch.tensor(np.stack(basis), dtype=torch.float32))
        self.register_buffer("degrees", torch.tensor(degrees, dtype=torch.long))
        self.register_buffer("quadrature", torch.tensor(np.repeat(weights * np.pi/n, 2*n), dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.kernel = nn.Parameter(0.2 * torch.randn(4, 4, lmax))
            self.project = nn.Conv2d(4, 2, 1)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        basis = self.basis.to(dtype=x.dtype)
        coeff = torch.einsum("bcx,kx->bck", x.flatten(2) * self.quadrature, basis)
        filtered = torch.einsum("bck,cok->bok", coeff, self.kernel.index_select(2, self.degrees))
        field = torch.einsum("bok,kx->box", filtered, basis).reshape(x.shape[0], 4, *x.shape[-2:])
        return self.project(torch.nn.functional.gelu(field + x))
