"""AFNO standalone KernelSwift-style benchmark.

Reduced AFNO with patch lifting, two block-diagonal spectral updates, and patch reconstruction.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-32': {'grid': 32, 'shards': 1}, 'grid-64': {'grid': 64, 'shards': 1}}
DEFAULT_PROFILE = 'grid-32'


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
    n = profile["grid"]
    def weights():
        return torch.randn(4, 4, 4, dtype=torch.complex64, generator=generator) * 0.15
    return [torch.randn(2, 4, n, n, generator=generator), weights(), weights()]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.embed = nn.Conv2d(4, 16, kernel_size=2, stride=2)
            self.decode = nn.ConvTranspose2d(16, 2, kernel_size=2, stride=2)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, w1, w2 = inputs
        x = self.embed(x)
        pieces = []
        shards = self.profile["shards"]
        for chunk, first, second in zip(x.chunk(shards, dim=1), w1.chunk(shards), w2.chunk(shards)):
            h, w = chunk.shape[-2:]
            spectrum = torch.fft.rfft2(chunk, norm="ortho").reshape(chunk.shape[0], -1, 4, h, w // 2 + 1)
            mix = torch.einsum("bgyhw,gyz->bgzhw", spectrum, first)
            mix = torch.view_as_complex(torch.relu(torch.view_as_real(mix)).contiguous())
            mix = torch.einsum("bgyhw,gyz->bgzhw", mix, second)
            mix = torch.view_as_complex(torch.nn.functional.softshrink(torch.view_as_real(mix), 0.01).contiguous())
            y = torch.fft.irfft2(mix.reshape_as(spectrum.flatten(1, 2)), s=(h, w), norm="ortho")
            pieces.append(chunk + y)
        return self.decode(pieces[0])
