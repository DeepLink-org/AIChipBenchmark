"""FFNO

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/ffno.py#L205
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/tests/models/ffno/test_ffno.py#L48
Uses the MindScience FFNO unit-test dimensions, two blocks, two retained modes per axis, shared Fourier weights and right padding eight.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-6-1d': {'dims': 1, 'grid': (6,), 'width': 2, 'modes': 2, 'padding': 8, 'layers': 2, 'batch': 2}, 'official-6-2d': {'dims': 2, 'grid': (6, 6), 'width': 2, 'modes': 2, 'padding': 8, 'layers': 2, 'batch': 2}, 'official-6-3d': {'dims': 3, 'grid': (6, 6, 6), 'width': 2, 'modes': 2, 'padding': 8, 'layers': 2, 'batch': 2}}
DEFAULT_PROFILE = 'official-6-1d'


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
    return [torch.ones((profile['batch'], *profile['grid'], 2))]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        d = self.profile['dims']
        self.lifting = nn.Linear(d + 2, 2)
        self.projection = nn.Sequential(nn.Linear(2, 128), nn.Linear(128, 2))
        self.real = nn.Parameter(torch.rand(d, 2, 2, 2))
        self.imag = nn.Parameter(torch.rand(d, 2, 2, 2))
        self.backcasts = nn.ModuleList(nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2), nn.LayerNorm(2))
                                       for _ in range(self.profile['layers']))
        axes = [torch.linspace(0, 1, length) for length in self.profile['grid']]
        self.register_buffer('coordinates', torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1))

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, = inputs
        d = self.profile['dims']
        padding = self.profile['padding']
        keep = self.profile['modes']
        x = self.lifting(torch.cat((x, self.coordinates.expand(*x.shape[:-1], d)), dim=-1))
        x = torch.nn.functional.pad(x.movedim(-1, 1), (0, padding) * d).movedim(1, -1)
        weight = torch.complex(self.real, self.imag)
        for layer in self.backcasts:
            contributions = []
            for a in range(d):
                axis = a + 1
                values = x.movedim(axis, -2)
                frequencies = torch.fft.rfft(values, dim=-2)
                transformed = torch.zeros_like(frequencies)
                transformed[..., :keep, :] = torch.einsum('...ki,iok->...ko', frequencies[..., :keep, :], weight[a])
                contributions.append(torch.fft.irfft(transformed, n=x.size(axis), dim=-2).movedim(-2, axis))
            b = layer(sum(contributions))
            x = x + b
        crop = (slice(None),) + (slice(None, -padding),) * d + (slice(None),)
        return self.projection(b[crop])
