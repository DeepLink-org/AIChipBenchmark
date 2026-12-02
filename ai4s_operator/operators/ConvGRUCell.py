"""ConvGRUCell standalone KernelSwift-style benchmark.

Original PaddleScience spatial recurrent cell.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn
import paddle
from paddle import nn as pnn


PROFILES = {'grid-24': {'side': 24, 'channels': 4}, 'grid-64': {'side': 64, 'channels': 8}}
DEFAULT_PROFILE = 'grid-24'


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
    shape = (2, profile["channels"], profile["side"], profile["side"])
    return [torch.randn(shape, generator=generator) for _ in range(2)]


# Derived from PaddleScience under Apache-2.0.
class ConvGRUCell(pnn.Layer):
    """A ConvGRU implementation.

    Args:
        kernel_size: kernel size of the convolutions. Default: 3.
        sn_eps: constant for spectral normalization. Default: 1e-4.
    """

    def __init__(
        self, input_channels: int, output_channels: int, kernel_size=3, sn_eps=0.0001
    ):
        super().__init__()
        self._kernel_size = kernel_size
        self._sn_eps = sn_eps
        self.read_gate_conv = pnn.utils.spectral_norm(
            layer=pnn.Conv2D(
                in_channels=input_channels,
                out_channels=output_channels,
                kernel_size=(kernel_size, kernel_size),
                padding=1,
            ),
            eps=sn_eps,
        )
        self.update_gate_conv = pnn.utils.spectral_norm(
            layer=pnn.Conv2D(
                in_channels=input_channels,
                out_channels=output_channels,
                kernel_size=(kernel_size, kernel_size),
                padding=1,
            ),
            eps=sn_eps,
        )
        self.output_conv = pnn.utils.spectral_norm(
            layer=pnn.Conv2D(
                in_channels=input_channels,
                out_channels=output_channels,
                kernel_size=(kernel_size, kernel_size),
                padding=1,
            ),
            eps=sn_eps,
        )

    def forward(self, x, prev_state):
        """
        ConvGRU forward, returning the current+new state

        Args:
            x: Input tensor
            prev_state: Previous state

        Returns:
            New tensor plus the new state
        """
        xh = paddle.concat(x=[x, prev_state], axis=1)
        read_gate = pnn.functional.sigmoid(x=self.read_gate_conv(xh))
        update_gate = pnn.functional.sigmoid(x=self.update_gate_conv(xh))
        gated_input = paddle.concat(x=[x, read_gate * prev_state], axis=1)
        c = pnn.functional.relu(x=self.output_conv(gated_input))
        out = update_gate * prev_state + (1.0 - update_gate) * c
        new_state = out
        return out, new_state


def to_paddle(value):
    return paddle.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(value.detach().contiguous()))


def to_torch(value):
    return torch.from_dlpack(paddle.utils.dlpack.to_dlpack(value.detach()))


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        paddle.seed(173)
        channels = self.profile["channels"]
        self.op = ConvGRUCell(2 * channels, channels)
        self.op.eval()

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        return tuple(to_torch(value) for value in self.op(*(to_paddle(value) for value in inputs)))
