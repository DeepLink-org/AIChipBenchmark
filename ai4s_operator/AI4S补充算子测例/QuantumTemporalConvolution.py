# !/usr/bin/env python3
# Copyright (c) 2023 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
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

"""QuantumTemporalConvolution

Implementation: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/qml/bert_qtc.py#L35
Profile source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/applications/intent_classification/introduction_en.ipynb
Paddle Quantum intent inference example at the QuantumTemporalConvolution boundary. Uses batch one, 768 inputs, one filter, five qubits, two ComplexEntangledLayer blocks and symmetric padding of two. The window-count expression, RX encoding, U3 + cyclic CNOT layers and all local Z readouts are preserved. BERT embeddings and learned angles are deterministic synthetic fixtures.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

PROFILES = {'official-bert-qtc-inference': {'batch': 1, 'features': 768, 'qubits': 5, 'filters': 1, 'depth': 2, 'pad': 2}}
DEFAULT_PROFILE = 'official-bert-qtc-inference'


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
    p=profile
    return [torch.rand(p['batch'],p['features'],generator=generator),torch.rand(p['filters'],p['depth'],p['qubits'],3,generator=generator)]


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


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        x, parameters=inputs
        p=self.profile
        qubits=p['qubits']
        padded=F.pad(x,(p['pad'],p['pad']))
        length=padded.size(1)-qubits-1
        windows=padded.unfold(1,qubits,1)[:,:length]
        state=torch.ones((*windows.shape[:2],1),dtype=torch.complex64,device=x.device)
        for mode in range(qubits):
            half=windows[...,mode]/2
            pair=torch.stack((half.cos(),-1j*half.sin()),dim=-1)
            state=(state.unsqueeze(-1)*pair.unsqueeze(-2)).flatten(-2)
        bits=torch.arange(2**qubits,device=x.device)
        measure=1-2*((bits[:,None]>>torch.arange(qubits-1,-1,-1,device=x.device)[None,:])&1)
        filters=[]
        for filt in parameters:
            signal=state.unflatten(-1,(2,)*qubits)
            for layer in filt:
                for mode,angles in enumerate(layer):
                    signal=rotate(signal,u3(angles),mode,qubits)
                signal=cnot_ring(signal,qubits)
            population=signal.flatten(start_dim=-qubits).abs().square()
            filters.append(population @ measure.to(population.dtype))
        return torch.cat(filters,dim=1)
