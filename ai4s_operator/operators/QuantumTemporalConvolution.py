"""QuantumTemporalConvolution standalone KernelSwift-style benchmark.

BERT-QTC style short-window rotation encoding, entangling filters and per-qubit Z expectation readout.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'width-32': {'width': 32, 'qubits': 3, 'depth': 1}, 'width-128': {'width': 128, 'qubits': 4, 'depth': 2}}
DEFAULT_PROFILE = 'width-32'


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
    n, k = profile["width"], profile["qubits"]
    return [torch.randn(4, n, generator=generator), torch.randn(3, profile["depth"], k, 3, generator=generator)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        signal, weights = inputs
        k = self.profile["qubits"]
        windows = torch.nn.functional.pad(signal, (1, 1)).unfold(-1, k, 1)[..., :-2, :]
        indices = torch.arange(2**k, device=signal.device)
        bits = ((indices[:, None] >> torch.arange(k, device=signal.device)) & 1).bool()
        angles = windows[..., None, :] / 2
        state = torch.where(bits, -1j * angles.sin(), angles.cos()).prod(-1)
        outputs = []
        for bank in weights:
            values = state
            for layer in bank:
                for mode, (alpha, beta, gamma) in enumerate(layer):
                    zero = ~bits[:, mode]
                    phased = values * torch.exp(torch.where(zero, -0.5j * alpha, 0.5j * alpha))
                    flip = phased[..., indices ^ (1 << mode)]
                    mixed = phased * (beta/2).cos() + torch.where(zero, -1, 1) * flip * (beta/2).sin()
                    values = mixed * torch.exp(torch.where(zero, -0.5j * gamma, 0.5j * gamma))
                for mode in range(k):
                    target = (mode + 1) % k
                    values = values[..., indices ^ (bits[:, mode].long() << target)]
            outputs.append(values.abs().square() @ (1 - 2 * bits.long()).to(dtype=signal.dtype))
        return torch.cat(outputs, dim=1)
