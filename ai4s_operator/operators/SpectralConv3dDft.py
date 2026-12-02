"""SpectralConv3dDft standalone KernelSwift-style benchmark.

Selected low-frequency block of explicit matrix-DFT spectral convolution and reconstruction.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'grid-small': {'shape': (8, 8, 8), 'modes': 2}, 'grid-expanded': {'shape': (12, 12, 12), 'modes': 3}}
DEFAULT_PROFILE = 'grid-small'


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
    shape, keep = profile["shape"], profile["modes"]
    input_field = torch.randn((2, 3, *shape), dtype=torch.float64, generator=generator)
    count = (2 * keep) ** (len(shape) - 1) * keep
    weight = torch.randn((3, 4, count), dtype=torch.complex128, generator=generator) * 0.17
    return [input_field, weight]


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
        field, weights = inputs
        shape = field.shape[2:]
        half = matrix_dft(field)[..., :shape[-1] // 2 + 1]
        indices = retained_indices(half.shape[2:], self.profile["modes"], field.device)
        mixed = spectral_mix(half, weights, indices)
        return matrix_dft(expand_half(mixed, shape), inverse=True).real
