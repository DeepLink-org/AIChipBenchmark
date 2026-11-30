"""
EvoModalFFTStateUpdate - modal FFT state update used by StripedHyena/Evo
prefill paths.

Static source:
  repos/togethercomputer__evo-1-131k-base/engine.py:
  HyenaInferenceEngine.prefill_via_modal_fft and _compute_state

Core operation:
  1. Convert complex modal poles to time-domain state filters.
  2. FFT the input and modal filters at 2L length.
  3. Multiply in frequency space and inverse FFT to recover per-state history.

Notes:
  - Static candidate only; not yet validated with runtime profiler evidence.
  - Source Evo config uses hidden_size=4096, state_size=8, max_seqlen=131072.
    This sample uses smaller hidden/length defaults to keep standalone tests
    practical; the operation is identical.
"""

import torch
import torch.nn as nn


def evo_modal_fft_state_update(u, poles, t):
    """Functional core.

    u: [batch, hidden, seq_len]
    poles: complex tensor [hidden, state]
    t: [1, 1, seq_len]
    """
    batch, _, seq_len = u.shape
    fft_size = 2 * seq_len
    input_fft = torch.fft.rfft(u.to(torch.float32), n=fft_size)
    state_s = poles[..., None] ** t.to(poles.device)
    state_fft = torch.fft.fft(state_s, n=fft_size).repeat(batch, 1, 1, 1)
    # input_fft holds only the non-negative frequencies (rfft of a real signal);
    # slice state_fft to the same length before multiplying, then irfft.
    state = torch.fft.irfft(
        input_fft[..., None, :] * state_fft[..., : input_fft.shape[-1]],
        n=fft_size,
    )
    return state[..., :seq_len]


class Model(nn.Module):
    def __init__(self, hidden_size=512, state_size=8, seq_len=2048):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.pole_real = nn.Parameter(torch.randn(hidden_size, state_size) * 0.01)
        self.pole_imag = nn.Parameter(torch.randn(hidden_size, state_size) * 0.01)
        self.register_buffer("t", torch.arange(seq_len, dtype=torch.float32)[None, None, :])

    def forward(self, u):
        poles = torch.complex(self.pole_real, self.pole_imag)
        return evo_modal_fft_state_update(u, poles, self.t)


BATCH = 1
HIDDEN_SIZE = 512
STATE_SIZE = 8
SEQ_LEN = 2048


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(BATCH, HIDDEN_SIZE, SEQ_LEN)]


def get_init_inputs():
    return [HIDDEN_SIZE, STATE_SIZE, SEQ_LEN]
