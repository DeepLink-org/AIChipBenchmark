"""QuantumFisher standalone KernelSwift-style benchmark.

Calls PaddleQuantum QuantumFisher on a small synthetic state-vector circuit.
Profiles are synthetic workloads; they do not reproduce upstream performance.
"""

import torch
from torch import nn
import paddle
from paddle_quantum.ansatz import Circuit
from paddle_quantum.fisher import QuantumFisher

PROFILES = {'2-qubits': {'qubits': 2}, '4-qubits': {'qubits': 4}}
DEFAULT_PROFILE = '2-qubits'


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_init_inputs(profile_name=None):
    return [get_profile(profile_name)]


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    generator = torch.Generator().manual_seed(42)
    return [torch.rand(profile["qubits"], 2, generator=generator, dtype=torch.float64)]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        angles, = inputs
        coefficients = angles.detach().cpu().numpy()
        n = self.profile["qubits"]
        circuit = Circuit(n)
        for i in range(n):
            circuit.ry(i, param=paddle.to_tensor([coefficients[i, 0]], dtype="float64"))
            circuit.rz(i, param=paddle.to_tensor([coefficients[i, 1]], dtype="float64"))
        for i in range(n - 1):
            circuit.cnot([i, i + 1])
        result = QuantumFisher(circuit).get_qfisher_matrix()
        return torch.as_tensor(result, device=angles.device)
