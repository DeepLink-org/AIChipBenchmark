"""Evo-1 8K modal-FFT StripedHyena sequence mixer.

Extracted from the active sequence-mixing path spanning
ParallelGatedConvBlock.proj_norm, ParallelHyenaFilter, and out_filter_dense.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x, scale, eps):
    hidden_size = x.shape[-1]
    denominator = x.norm(2, dim=-1, keepdim=True) * hidden_size ** -0.5 + eps
    return scale * (x / denominator)


def modal_filter(poles, residues, seqlen, device):
    """Generate the real modal impulse response used by StripedHyena."""
    time = torch.arange(seqlen, device=device, dtype=torch.float32)[None, None]
    complex_residues = torch.view_as_complex(residues.to(torch.float32))
    log_poles = torch.view_as_complex(poles.to(torch.float32)).log()
    impulse = (complex_residues * (log_poles * time).exp()).real.sum(1)[None]
    return impulse


def modal_fft_mix(x1v, impulse, diagonal):
    """Source-faithful unfused FFT long convolution and diagonal residual."""
    seqlen = x1v.shape[-1]
    fft_size = 2 * seqlen
    h_f = torch.fft.rfft(impulse.to(torch.float32), n=fft_size) / fft_size
    x_f = torch.fft.fft(x1v.to(torch.float32), n=fft_size)[..., : h_f.shape[-1]]
    y = torch.fft.irfft(x_f * h_f, n=fft_size, norm="forward")[..., :seqlen]
    return (y.to(x1v.dtype) + x1v * diagonal.unsqueeze(-1))


class Model(nn.Module):
    """Torch-only Evo 8K sequence-mixing stage at the profiled production shape."""

    def __init__(
        self,
        hidden_size=4096,
        state_size=8,
        num_attention_heads=32,
        short_filter_length=3,
        max_seqlen=8192,
        eps=1e-6,
    ):
        super().__init__()
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.short_filter_length = short_filter_length
        self.max_seqlen = max_seqlen
        self.eps = eps

        self.pre_norm_scale = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.projections = nn.Linear(hidden_size, 3 * hidden_size, dtype=torch.bfloat16)
        self.short_filter_weight = nn.Parameter(
            torch.randn(3 * hidden_size, 1, short_filter_length, dtype=torch.bfloat16)
        )
        self.short_filter_bias = nn.Parameter(
            torch.randn(3 * hidden_size, dtype=torch.bfloat16)
        )
        self.diagonal = nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16))

        poles = torch.empty(hidden_size, state_size, 1, 2, dtype=torch.float32)
        poles[..., 0] = 1e-2 * torch.randn(hidden_size, state_size, 1)
        poles[..., 1] = 1e-3 * torch.randn(hidden_size, state_size, 1)
        self.poles = nn.Parameter(poles)
        self.residues = nn.Parameter(
            torch.randn(hidden_size, state_size, 1, 2, dtype=torch.float32)
        )
        self.out_filter_dense = nn.Linear(hidden_size, hidden_size, dtype=torch.bfloat16)

    def forward(self, x):
        batch, seqlen, hidden_size = x.shape
        if hidden_size != self.hidden_size:
            raise ValueError("input hidden dimension does not match the checkpoint")
        if seqlen > self.max_seqlen:
            raise ValueError("input sequence exceeds the 8K checkpoint context")

        projected = self.projections(
            rms_norm(x, self.pre_norm_scale, self.eps)
        ).transpose(1, 2)
        short = F.conv1d(
            projected,
            self.short_filter_weight,
            bias=None,
            stride=1,
            padding=self.short_filter_length - 1,
            groups=3 * hidden_size,
        )[..., :seqlen]
        short = short + self.short_filter_bias[None, :, None]

        split = short.reshape(
            batch,
            self.num_attention_heads,
            3 * self.head_size,
            seqlen,
        )
        x2 = split[:, :, : self.head_size].reshape(batch, hidden_size, seqlen)
        x1 = split[:, :, self.head_size : 2 * self.head_size].reshape(
            batch, hidden_size, seqlen
        )
        value = split[:, :, 2 * self.head_size :].reshape(
            batch, hidden_size, seqlen
        )

        impulse = modal_filter(self.poles, self.residues, seqlen, x.device)
        mixed = modal_fft_mix(x1 * value, impulse, self.diagonal) * x2
        return self.out_filter_dense(mixed.transpose(1, 2)) + x


def get_inputs():
    """Return the real profiled mixer shape [B=1, L=8192, D=4096]."""
    torch.manual_seed(42)
    return [torch.randn(1, 8192, 4096, dtype=torch.bfloat16)]


def get_init_inputs():
    return [4096, 8, 32, 3, 8192, 1e-6]
