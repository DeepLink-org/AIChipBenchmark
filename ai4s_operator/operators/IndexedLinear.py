"""IndexedLinear

Implementation: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_indexed_linear.py#L26
Profile source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/tests/primitives/segmented_polynomial_test.py#L472
Evaluates the pinned test descriptor’s exact segmented contractions and coefficients with basic Torch operations.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-batch5': {'batch': 5, 'widths': (768, 144), 'rows': (2, 5)}}
DEFAULT_PROFILE = 'official-batch5'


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
    data = [torch.randn(n, d, generator=generator) for n, d in zip((2, 5), (768, 144))]
    return data + [torch.randint(2, (5,), generator=generator).sort().values]


_DESCRIPTOR = ([(',...uv,...iu->...iv',
   (16, 48, 80),
   [([(0, 0, 256, (16, 16)), (1, 0, 16, (1, 16))], 0, 16),
    ([(0, 256, 512, (16, 16)), (1, 16, 64, (3, 16))], 1, 48),
    ([(0, 512, 768, (16, 16)), (1, 64, 144, (5, 16))], 2, 80)])],
 [0.25, 0.25, 0.25])


def segmented_product(tensors, operations, coefficients):
    """Contract each source tensor-product path and sum into its output segment."""
    shape = torch.broadcast_shapes(*(x.shape[:-1] for x in tensors))
    outputs = []
    for formula, widths, paths in operations:
        segments = [tensors[-1].new_zeros((*shape, width)) for width in widths]
        for source_segments, output_segment, output_width in paths:
            coefficient = next(coefficients).to(tensors[-1])
            operands = []
            for source, start, stop, subshape in source_segments:
                tensor = tensors[source]
                operands.append(tensor[..., start:stop].reshape(tensor.shape[:-1] + subshape))
            part = torch.einsum(formula, coefficient, *operands)
            part = part.reshape(*shape, output_width) if operands else part.reshape(output_width).expand(*shape, output_width)
            segments[output_segment] = segments[output_segment] + part
        outputs.append(torch.cat(segments, dim=-1))
    return torch.stack(outputs, dim=0).sum(dim=0) if len(outputs) > 1 else outputs[0]


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.operations, coeff = _DESCRIPTOR
        self.coefficient_names = []
        for i, value in enumerate(coeff):
            key = f'coefficient_{i}'
            self.register_buffer(key, torch.tensor(value))
            self.coefficient_names.append(key)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        coefficients = (getattr(self, key) for key in self.coefficient_names)
        values = (inputs[0][inputs[-1]], *inputs[1:-1])
        return segmented_product(values, self.operations, coefficients)
