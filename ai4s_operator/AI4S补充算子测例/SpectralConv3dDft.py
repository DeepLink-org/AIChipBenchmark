"""SpectralConv3dDft

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/models/neural_operator/fno_sp.py#L143
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/tests/models/fno/test_fno.py#L66
Uses the official MindScience unit-test grid, channel counts, retained modes and all-ones input. The spectral weights are seeded synthetic replacements for the test checkpoint.
"""





import torch
from torch import nn



PROFILES = {'official-6-3d': {'shape': (6, 6, 6), 'modes': 2, 'batch': 2, 'in_channels': 2, 'out_channels': 2}}
DEFAULT_PROFILE = 'official-6-3d'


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
    shape, keep = profile['shape'], profile['modes']
    count = (2 * keep) ** (len(shape) - 1) * keep
    field = torch.ones((profile['batch'], profile['in_channels'], *shape), dtype=torch.float32)
    weights = torch.randn((profile['in_channels'], profile['out_channels'], count), dtype=torch.complex64, generator=generator) * 0.17
    return [field, weights]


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
