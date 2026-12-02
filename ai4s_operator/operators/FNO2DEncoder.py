"""FNO2DEncoder standalone KernelSwift-style benchmark.

Reduced-width Fourier neural operator workload with learned spectral weights and pointwise updates.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-16': {'shape': (16, 16), 'keep': 3, 'layers': 3}, 'grid-32': {'shape': (32, 32), 'keep': 5, 'layers': 4}}
DEFAULT_PROFILE = 'grid-16'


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
    shape, keep = profile["shape"], profile["keep"]
    layers = profile["layers"]
    x = torch.randn((2, 4, *shape), generator=generator)
    lift = 0.25 * torch.randn(4 + len(shape), 4, generator=generator)
    freq = (2*keep) ** (len(shape) - 1) * keep
    weights = 0.2 * torch.randn(layers, 4, 4, freq, dtype=torch.complex64, generator=generator)
    local = 0.3 * torch.randn(layers, 4, 4, generator=generator)
    return [x, lift, weights, local]


def matrix_dft(field, inverse=False):
    result = field.to(torch.complex128 if field.dtype in (torch.float64, torch.complex128) else torch.complex64)
    for axis in range(2, field.ndim):
        n = field.shape[axis]
        coordinate = torch.arange(n, device=field.device, dtype=field.real.dtype)
        phase = (2j if inverse else -2j) * torch.pi / n * coordinate[:, None] * coordinate[None, :]
        transform = phase.exp()
        scale = n if inverse else 1
        result = (result.movedim(axis, -1) @ (transform / scale)).movedim(-1, axis)
    return result


def retained_indices(shape, keep, device):
    axes = []
    for axis, size in enumerate(shape):
        positive = torch.arange(keep, device=device)
        axes.append(positive if axis == len(shape) - 1 else torch.cat((
            positive, torch.arange(size - keep, size, device=device))))
    coords = torch.meshgrid(*axes, indexing="ij")
    flat = torch.zeros_like(coords[-1])
    for size, coordinate in zip(shape, coords):
        flat = flat * size + coordinate
    return flat.flatten()


def spectral_mix(spectrum, weight, indices):
    values = spectrum.flatten(2).index_select(-1, indices)
    mixed = torch.einsum("bik,iok->bok", values, weight)
    result = mixed.new_zeros(mixed.shape[0], mixed.shape[1], spectrum[0, 0].numel())
    return result.index_copy(-1, indices, mixed).reshape(mixed.shape[0], mixed.shape[1], *spectrum.shape[2:])


def expand_half(half, shape):
    mirror = half
    for axis, n in enumerate(shape[:-1], start=2):
        mirror = mirror.index_select(axis, (-torch.arange(n, device=half.device)) % n)
    last = torch.arange((shape[-1] - 1) // 2, 0, -1, device=half.device)
    return torch.cat((half, mirror.index_select(-1, last).conj()), -1)


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, lift, weights, local = inputs
        input_shape = x.shape[2:]

        coords = torch.meshgrid(*(torch.linspace(0, 1, n, device=x.device) for n in x.shape[2:]), indexing="ij")
        grid = torch.stack(coords)[None].expand(x.shape[0], -1, *x.shape[2:])
        x = torch.einsum("bi...,io->bo...", torch.cat((x, grid), dim=1), lift)
        x = torch.nn.functional.pad(x, (0, 2) * len(coords))

        axes = tuple(range(2, x.ndim))
        shape = x.shape[2:]
        for index, (spectral_weight, local_weight) in enumerate(zip(weights, local)):
            spectrum = torch.fft.rfftn(x, dim=axes, norm="ortho")
            indices = retained_indices(spectrum.shape[2:], self.profile["keep"], x.device)
            filtered = spectral_mix(spectrum, spectral_weight, indices)
            field = torch.fft.irfftn(filtered, s=shape, dim=axes, norm="ortho")
            x = field + torch.einsum("bi...,io->bo...", x, local_weight)
            if index < len(weights) - 1:
                x = torch.nn.functional.gelu(x)
        return x[(slice(None), slice(None), *(slice(0, n) for n in input_shape))]
