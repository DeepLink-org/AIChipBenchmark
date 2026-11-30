"""HyenaDNA sequence mixer with tiny-1K, small-32K, and medium-160K profiles.

All three checkpoints use the same order-2 Hyena operator. They differ only in
hidden width and sequence length, so this file keeps one implementation and
exposes the production shapes as named profiles.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


PROFILES = {
    "tiny-1k": {
        "d_model": 128,
        "seq_len": 1024,
        "max_seq_len": 1026,
    },
    "small-32k": {
        "d_model": 256,
        "seq_len": 32768,
        "max_seq_len": 32770,
    },
    "medium-160k": {
        "d_model": 256,
        "seq_len": 160000,
        "max_seq_len": 160002,
    },
}
DEFAULT_PROFILE = "tiny-1k"


def get_profile(profile_name):
    """Return a copy of a named workload profile."""
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        available = ", ".join(PROFILES)
        raise ValueError(
            f"unknown profile {profile_name!r}; choose one of: {available}"
        ) from exc


def fftconv(u, k, diagonal):
    """Frequency-domain long convolution plus the source diagonal residual."""
    seqlen = u.shape[-1]
    fft_size = 2 * seqlen
    k_f = torch.fft.rfft(k.to(torch.float32), n=fft_size) / fft_size
    u_f = torch.fft.rfft(u.to(torch.float32), n=fft_size)
    y = torch.fft.irfft(u_f * k_f, n=fft_size, norm="forward")[..., :seqlen]
    return (y + u * diagonal.unsqueeze(-1)).to(u.dtype)


def hyena_dna_sequence_mixer(
    x,
    in_proj_weight,
    in_proj_bias,
    short_filter_weight,
    short_filter_bias,
    implicit_weights,
    implicit_biases,
    freq,
    deltas,
    filter_bias,
    out_proj_weight,
    out_proj_bias,
    z,
    t,
):
    """Functional order-2 HyenaDNA mixer with explicit tensor inputs."""
    _, seqlen, d_model = x.shape
    if z.shape[1] < seqlen or t.shape[1] < seqlen:
        raise ValueError("input sequence exceeds the configured maximum length")

    u = F.linear(x, in_proj_weight, in_proj_bias).transpose(1, 2)
    short = F.conv1d(
        u,
        short_filter_weight,
        short_filter_bias,
        padding=2,
        groups=3 * d_model,
    )[..., :seqlen]
    x0, x1, value = short.split(d_model, dim=1)

    h = z[:, :seqlen]
    for index, weight in enumerate(implicit_weights):
        h = F.linear(h, weight, implicit_biases[index])
        if index < len(implicit_weights) - 1:
            h = torch.sin(freq * h)
    h = h * (torch.exp(-t[:, :seqlen] * deltas.abs()) + 0.05)
    kernel = h[0].transpose(0, 1)

    value = fftconv(value * x1, kernel, filter_bias)
    return F.linear((value * x0).transpose(1, 2), out_proj_weight, out_proj_bias)


class Model(nn.Module):
    """Parameterizable wrapper shared by all HyenaDNA workload profiles."""

    def __init__(
        self,
        d_model=128,
        max_seq_len=1026,
        short_filter_order=3,
        filter_order=64,
        activation_freq=10.0,
        num_inner_mlps=2,
    ):
        super().__init__()
        if num_inner_mlps != 2:
            raise ValueError("this checkpoint uses two inner filter MLPs")
        self.d_model = d_model
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.short_filter = nn.Conv1d(
            3 * d_model,
            3 * d_model,
            short_filter_order,
            padding=2,
            groups=3 * d_model,
        )
        self.implicit_filter = nn.ModuleList(
            [
                nn.Linear(5, filter_order),
                nn.Linear(filter_order, filter_order),
                nn.Linear(filter_order, filter_order),
                nn.Linear(filter_order, d_model, bias=False),
            ]
        )
        self.freq = nn.Parameter(torch.full((1, filter_order), activation_freq))
        self.filter_bias = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model)

        t = torch.linspace(0, 1, max_seq_len)[None, :, None]
        t_rescaled = torch.linspace(0, max_seq_len - 1, max_seq_len)[None, :, None]
        angular = 2 * math.pi * t_rescaled / max_seq_len
        frequencies = torch.linspace(1e-4, 1, 2)[None, None]
        z = torch.cat(
            [t, torch.cos(-frequencies * angular), torch.sin(-frequencies * angular)],
            dim=-1,
        )
        max_decay = math.log(1e-2) / 0.3
        min_decay = math.log(1e-2) / 1.5
        deltas = torch.linspace(min_decay, max_decay, d_model)[None, None]
        self.register_buffer("z", z)
        self.register_buffer("t", t)
        self.register_buffer("deltas", deltas)

    @classmethod
    def from_profile(cls, profile_name, **overrides):
        """Construct a model from a named shape profile."""
        profile = get_profile(profile_name)
        profile.pop("seq_len")
        profile.update(overrides)
        return cls(**profile)

    def forward(self, x):
        weights = [layer.weight for layer in self.implicit_filter]
        biases = [layer.bias for layer in self.implicit_filter]
        return hyena_dna_sequence_mixer(
            x,
            self.in_proj.weight,
            self.in_proj.bias,
            self.short_filter.weight,
            self.short_filter.bias,
            weights,
            biases,
            self.freq,
            self.deltas,
            self.filter_bias,
            self.out_proj.weight,
            self.out_proj.bias,
            self.z,
            self.t,
        )


def get_inputs(profile_name=None):
    """Return one input tensor for the selected production shape profile."""
    profile = get_profile(profile_name or DEFAULT_PROFILE)
    torch.manual_seed(42)
    return [
        torch.randn(
            1,
            profile["seq_len"],
            profile["d_model"],
            dtype=torch.float32,
        )
    ]


def get_init_inputs(profile_name=None):
    """Return constructor arguments for the selected shape profile."""
    profile = get_profile(profile_name or DEFAULT_PROFILE)
    return [profile["d_model"], profile["max_seq_len"], 3, 64, 10.0, 2]
