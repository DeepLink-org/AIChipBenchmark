# !/usr/bin/env python3
# Copyright (c) 2022 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VQESolver

Implementation: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/qchem/algorithm.py#L60
Profile source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/tutorials/quantum_simulation/VQE_EN.ipynb
The GroundStateSolver differentiable energy objective. It uses the official H2 STO-3G Hamiltonian printed in the Paddle Quantum notebook and its four-qubit depth-two RY plus cyclic CNOT circuit followed by final RY gates. It benchmarks the energy evaluation of a step and can be differentiated by PyTorch; the outer optimizer loop is outside this case boundary.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-h2-sto3g-depth2': {'qubits': 4, 'depth': 2}}
DEFAULT_PROFILE = 'official-h2-sto3g-depth2'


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
    return [torch.rand((profile['depth']+1,profile['qubits']),generator=generator,dtype=torch.float64)]


def rotate(state, gate, mode, qubits):
    axis=state.ndim-qubits+mode
    moved=state.movedim(axis,-1)
    return (moved @ gate.transpose(-1,-2)).movedim(-1,axis)


def cnot_ring(state, qubits):
    flat=state.flatten(start_dim=-qubits)
    index=torch.arange(2**qubits,device=state.device)
    # Gather with the inverse sequence because each controlled-NOT is its own inverse.
    for control in reversed(range(qubits)):
        ctrl, dest = qubits-1-control, qubits-1-((control+1)%qubits)
        index=index^(((index>>ctrl)&1)<<dest)
    return flat[...,index].reshape_as(state)


def u3(theta):
    angle,phi,phase=theta.unbind(-1)
    c,s=(angle/2).cos(),(angle/2).sin()
    return torch.stack((c, -s*torch.exp(1j*phase), s*torch.exp(1j*phi), c*torch.exp(1j*(phi+phase)))).reshape(2,2)



def ry(angle):
    c,s=(angle/2).cos(),(angle/2).sin()
    return torch.stack((c,-s,s,c)).reshape(2,2)


def make_hamiltonian():
    matrices={'I':[[1,0],[0,1]],'X':[[0,1],[1,0]],'Y':[[0,-1j],[1j,0]],'Z':[[1,0],[0,-1]]}
    terms = [(-0.0970662681676312, 'IIII'), (0.1714128264477692, 'ZIII'), (0.17141282644776926, 'IZII'), (-0.22343153690813466, 'IIZI'), (-0.22343153690813466, 'IIIZ'), (0.16868898170361213, 'ZZII'), (0.12062523483390417, 'ZIZI'), (0.16592785033770344, 'ZIIZ'), (0.16592785033770344, 'IZZI'), (0.12062523483390417, 'IZIZ'), (0.1744128761226159, 'IIZZ'), (-0.04530261550379927, 'XXYY'), (0.04530261550379927, 'XYYX'), (0.04530261550379927, 'YXXY'), (-0.04530261550379927, 'YYXX')]
    hamiltonian=torch.zeros((16,16),dtype=torch.complex128)
    for weight, string in terms:
        block=torch.ones((1,1),dtype=torch.complex128)
        for op in string:
            block=torch.kron(block,torch.tensor(matrices[op],dtype=block.dtype))
        hamiltonian+=weight*block
    return hamiltonian.real


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        self.register_buffer('hamiltonian',make_hamiltonian())

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        theta, = inputs
        qubits=self.profile['qubits']
        state=theta.new_zeros(2**qubits)
        state[0]=1
        signal=state.reshape((2,)*qubits)
        for idx, layer in enumerate(theta):
            for mode, angle in enumerate(layer):
                signal=rotate(signal,ry(angle),mode,qubits)
            if idx<self.profile['depth']:
                signal=cnot_ring(signal,qubits)
        state=signal.flatten()
        return state @ self.hamiltonian.to(state) @ state
