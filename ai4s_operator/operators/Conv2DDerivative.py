"""Conv2DDerivative standalone KernelSwift-style benchmark.

Original PaddleScience PhyCRNet fixed finite-difference convolution.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import paddle
from paddle import nn as pnn


PROFILES = {'grid-32': {'side': 32, 'step': 0.125}, 'grid-96': {'side': 96, 'step': 0.0625}}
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
    shape = (2, 1) + (profile["side"],) * 2
    return [torch.randn(shape, generator=generator)]


# Derived from PaddleScience PhyCRNet under Apache-2.0.
class Conv2DDerivative(pnn.Layer):
    def __init__(self, der_filter, resol, kernel_size=3, name=""):
        super(Conv2DDerivative, self).__init__()

        self.resol = resol  # constant in the finite difference
        self.name = name
        self.input_channels = 1
        self.output_channels = 1
        self.kernel_size = kernel_size

        self.padding = int((kernel_size - 1) / 2)
        self.filter = pnn.Conv2D(
            self.input_channels,
            self.output_channels,
            self.kernel_size,
            1,
            padding=0,
            bias_attr=False,
        )

        # Fixed gradient operator
        self.filter.weight = self.create_parameter(
            shape=self.filter.weight.shape,
            dtype=self.filter.weight.dtype,
            default_initializer=pnn.initializer.Assign(
                paddle.to_tensor(
                    der_filter, dtype=paddle.get_default_dtype(), stop_gradient=True
                )
            ),
        )
        self.filter.weight.stop_gradient = True

    def forward(self, input):
        derivative = self.filter(input)
        return derivative / self.resol


def to_paddle(value):
    return paddle.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(value.detach().contiguous()))


def to_torch(value):
    return torch.from_dlpack(paddle.utils.dlpack.to_dlpack(value.detach()))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        stencil = paddle.to_tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], dtype="float32").reshape([1, 1] + [3] * 2)
        self.op = Conv2DDerivative(stencil, self.profile["step"] ** 2)
        self.op.eval()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, = inputs
        return to_torch(self.op(to_paddle(field)))
