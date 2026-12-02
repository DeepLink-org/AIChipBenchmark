# FFT_for_Period is derived from PaddleScience ppsci/arch/stafnet.py.
# SPDX-License-Identifier: Apache-2.0
"""FFT_for_Period benchmark.

Calls PaddleScience's original period selector on synthetic multi-frequency signals. Requires PaddlePaddle.
"""

from __future__ import annotations

import torch
from torch import nn
import paddle


PROFILES = {'length-96': {'length': 96, 'batch': 2, 'channels': 4, 'top': 2}, 'length-480': {'length': 480, 'batch': 4, 'channels': 8, 'top': 3}}
DEFAULT_PROFILE = 'length-96'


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
    t = torch.arange(profile["length"], dtype=torch.float32)
    signal = (3 * torch.sin(torch.pi * t / 6) + 2 * torch.cos(torch.pi * t / 12)
              + torch.sin(torch.pi * t / 4))
    noise = torch.randn(profile["batch"], profile["length"], profile["channels"], generator=generator) * 0.04
    return [signal[None, :, None] + noise]


def FFT_for_Period(x, k=2):
    xf = paddle.fft.rfft(x=x, axis=1)
    frequency_list = paddle.abs(xf).mean(axis=0).mean(axis=-1)
    frequency_list[0] = 0
    _, top_list = paddle.topk(k=k, x=frequency_list)
    top_list = top_list.detach().cpu().numpy()
    period = tuple(x.shape)[1] // top_list
    return period, paddle.index_select(
        paddle.abs(xf).mean(axis=-1), paddle.to_tensor(top_list), axis=1
    )


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, x):
        if x.is_cuda:
            raise RuntimeError("This PaddleScience bridge is a CPU case")
        tensor = paddle.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(x.detach().contiguous()))
        period, amplitude = FFT_for_Period(tensor, k=self.profile["top"])
        return torch.as_tensor(period.copy()), torch.from_dlpack(paddle.utils.dlpack.to_dlpack(amplitude.detach()))
