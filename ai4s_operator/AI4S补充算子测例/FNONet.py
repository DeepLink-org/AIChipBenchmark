"""FNONet

Implementation: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/ppsci/arch/tfnonet.py#L13
Profile source: https://github.com/PaddlePaddle/PaddleScience/blob/c0c71321b334dc2c7aa37e56821b7aaf0a1889dd/examples/neuraloperator/conf/tfno_darcyflow_pretrain.yaml#L34
Uses the official Darcy-flow TFNO pretraining configuration. Includes the documented grid sizes, channels, retained modes, four residual blocks and group normalization; inputs and parameters are synthetic.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-16x16': {'batch': 16, 'shape': (16, 16), 'modes': (16, 16), 'channels': 3, 'width': 32, 'layers': 4}, 'official-32x32': {'batch': 16, 'shape': (32, 32), 'modes': (16, 16), 'channels': 3, 'width': 32, 'layers': 4}}
DEFAULT_PROFILE = 'official-16x16'


def get_profile(profile_name=None):
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[name])
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {tuple(PROFILES)}") from None


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    return [torch.randn(profile['batch'], profile['channels'], *profile['shape'], generator=generator)]


class FourierLayer(nn.Module):
    def __init__(self, channels, modes, spherical):
        super().__init__()
        self.spherical = spherical
        shape = (channels, channels, modes[0]) if spherical else (channels, channels, modes[0], modes[1] // 2 + 1)
        self.real = nn.Parameter(torch.randn(shape) * channels ** -0.5)
        self.imag = nn.Parameter(torch.randn(shape) * channels ** -0.5)
        self.bias = nn.Parameter(torch.randn(1, channels, 1, 1) * channels ** -0.5)
        self.skip = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x, analysis, synthesis):
        weights = torch.complex(self.real, self.imag)
        if self.spherical:
            longitudinal = (2 * torch.pi) * torch.fft.rfft(x, dim=-1, norm='forward')[..., :analysis.size(0)]
            coefficients = torch.einsum('bikm,mlk->bilm', longitudinal, analysis.to(longitudinal.dtype))
            coefficients = torch.einsum('bilm,iol->bolm', coefficients, weights)
            spectrum = torch.einsum('bolm,mlk->bokm', coefficients, synthesis.to(coefficients.dtype))
            spectral = torch.fft.irfft(spectrum, n=x.size(-1), dim=-1, norm='forward')
        else:
            spectrum = torch.fft.fftshift(torch.fft.rfft2(x, norm='forward'), dim=-2)
            h, w = weights.shape[-2:]
            offset = (spectrum.size(-2) - h) // 2
            output = torch.zeros_like(spectrum)
            output[:, :, offset:offset + h, :w] = torch.einsum('bihw,iohw->bohw', spectrum[:, :, offset:offset + h, :w], weights)
            spectral = torch.fft.irfft2(torch.fft.fftshift(output, dim=-2), s=x.shape[-2:], norm='forward')
        return self.norm(spectral + self.bias) + self.skip(x)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        width = self.profile['width']
        self.layers = nn.ModuleList(FourierLayer(width, self.profile['modes'], False) for _ in range(self.profile['layers']))
        self.lifting = nn.Sequential(nn.Conv2d(3, 256, 1), nn.GELU(), nn.Conv2d(256, width, 1))
        self.projection = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
        self.analysis = self.synthesis = None

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        x = self.lifting(x)
        for i, layer in enumerate(self.layers):
            x = layer(x, self.analysis, self.synthesis)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.gelu(x)
        return self.projection(x)
