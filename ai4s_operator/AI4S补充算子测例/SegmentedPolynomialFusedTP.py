"""SegmentedPolynomialFusedTP

Implementation: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_fused_tp.py#L75
Profile source: https://github.com/NVIDIA/cuEquivariance/blob/a95ec43ce79ea27db8b5aa52f5eb3f0446a3d0b2/cuequivariance_torch/tests/primitives/segmented_polynomial_test.py#L367
Evaluates the pinned test descriptor’s exact segmented contractions and coefficients with basic Torch operations.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-batch5': {'batch': 5, 'widths': (80, 64, 9), 'rows': (5, 5, 5)}}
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
    data = [torch.randn(n, d, generator=generator) for n, d in zip((5, 5, 5), (80, 64, 9))]
    return data


_DESCRIPTOR = ([(',...u,...u,...->...u',
   (16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16),
   [([(0, 0, 16, (16,)), (1, 0, 16, (16,)), (2, 0, 1, ())], 0, 16),
    ([(0, 32, 48, (16,)), (1, 0, 16, (16,)), (2, 1, 2, ())], 2, 16),
    ([(0, 32, 48, (16,)), (1, 0, 16, (16,)), (2, 2, 3, ())], 3, 16),
    ([(0, 32, 48, (16,)), (1, 0, 16, (16,)), (2, 3, 4, ())], 4, 16),
    ([(0, 48, 64, (16,)), (1, 16, 32, (16,)), (2, 0, 1, ())], 5, 16),
    ([(0, 48, 64, (16,)), (1, 32, 48, (16,)), (2, 0, 1, ())], 6, 16),
    ([(0, 48, 64, (16,)), (1, 48, 64, (16,)), (2, 0, 1, ())], 7, 16),
    ([(0, 16, 32, (16,)), (1, 16, 32, (16,)), (2, 1, 2, ())], 1, 16),
    ([(0, 16, 32, (16,)), (1, 32, 48, (16,)), (2, 2, 3, ())], 1, 16),
    ([(0, 16, 32, (16,)), (1, 48, 64, (16,)), (2, 3, 4, ())], 1, 16),
    ([(0, 64, 80, (16,)), (1, 16, 32, (16,)), (2, 4, 5, ())], 10, 16),
    ([(0, 64, 80, (16,)), (1, 16, 32, (16,)), (2, 5, 6, ())], 9, 16),
    ([(0, 64, 80, (16,)), (1, 16, 32, (16,)), (2, 6, 7, ())], 8, 16),
    ([(0, 64, 80, (16,)), (1, 16, 32, (16,)), (2, 8, 9, ())], 8, 16),
    ([(0, 64, 80, (16,)), (1, 32, 48, (16,)), (2, 5, 6, ())], 8, 16),
    ([(0, 64, 80, (16,)), (1, 32, 48, (16,)), (2, 6, 7, ())], 9, 16),
    ([(0, 64, 80, (16,)), (1, 32, 48, (16,)), (2, 7, 8, ())], 10, 16),
    ([(0, 64, 80, (16,)), (1, 48, 64, (16,)), (2, 4, 5, ())], 8, 16),
    ([(0, 64, 80, (16,)), (1, 48, 64, (16,)), (2, 6, 7, ())], 10, 16),
    ([(0, 64, 80, (16,)), (1, 48, 64, (16,)), (2, 7, 8, ())], 9, 16),
    ([(0, 64, 80, (16,)), (1, 48, 64, (16,)), (2, 8, 9, ())], 10, 16)])],
 [1.0,
  0.9999999999999999,
  1.0000000000000002,
  0.9999999999999999,
  0.9999999999999999,
  1.0000000000000002,
  0.9999999999999999,
  0.5773502691896257,
  0.5773502691896258,
  0.5773502691896257,
  0.5477225575051661,
  0.5477225575051661,
  -0.31622776601683794,
  -0.5477225575051661,
  0.5477225575051661,
  0.632455532033676,
  0.5477225575051661,
  0.5477225575051661,
  -0.31622776601683794,
  0.5477225575051661,
  0.5477225575051661])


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
        values = inputs
        return segmented_product(values, self.operations, coefficients)
