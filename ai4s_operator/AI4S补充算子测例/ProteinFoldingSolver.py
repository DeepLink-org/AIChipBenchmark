# !/usr/bin/env python3
# Copyright (c) 2022 Institute for Quantum Computing, Baidu Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the 'License');
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an 'AS IS' BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ProteinFoldingSolver

Implementation: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/paddle_quantum/biocomputing/algorithm.py#L37
Profile source: https://github.com/PaddlePaddle/Quantum/blob/760c787f29e18db77ec6fba5e91da6166ae6599e/applications/protein_folding/config.toml
Paddle Quantum protein-folding CVaR loss on the official lattice demo Hamiltonian and alpha=0.5. The Hamiltonian is precomputed from the pinned model using its public demonstration config. Inputs are synthetic basis probabilities, so the benchmark covers CVaR evaluation and does not run the ansatz, optimizer or structure generation. It preserves the pinned source cutoff rule where defined and uses the last energy if there is no subsequent basis term.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-lattice-cvar': {'qubits': 8, 'alpha': 0.5}}
DEFAULT_PROFILE = 'official-lattice-cvar'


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
    energy=torch.tensor((30.0, 66.81, 63.36, 100.17, 20.0, 196.81, 213.36, 390.17, 20.0, 76.81, 73.36, 130.17000000000002, 30.0, 66.81, 43.36, 80.17, 10.0, 186.81, 43.36, 220.17000000000002, 20.0, 56.81, 93.36, 130.17000000000002, 10.0, 66.81, 43.36, 100.17, 20.0, 56.81, 93.36, 130.17000000000002, 10.0, 226.81, 63.36, 280.17, 10.0, 226.81, 203.36, 420.17, 20.0, 56.81, 53.36, 90.17, 20.0, 16.810000000000002, 33.36, 30.17, 10.0, 566.81, 183.36, 740.1700000000001, 10.0, 566.81, 403.36, 960.1700000000001, 10.0, 366.81, 183.36, 540.1700000000001, 30.0, 66.81, 63.36, 100.17, 10.0, 186.81, 563.36, 740.17, 0.0, 2036.81, 2273.36, 4310.17, 0.0, 896.81, 1233.3600000000001, 2130.17, 10.0, 566.81, 963.36, 1520.17, 10.0, 46.81, 43.36, 80.17, 20.0, 196.81, 213.36, 390.17, 10.0, 66.81, 63.36, 120.17, 20.0, 56.81, 33.36, 70.17, 0.0, 216.81, 353.36, 570.1700000000001, 0.0, 1376.81, 1413.3600000000001, 2790.17, 10.0, 186.81, 363.36, 540.1700000000001, 10.0, 226.81, 423.36, 640.1700000000001, 0.0, 556.81, 553.36, 1110.17, 0.0, 2036.81, 1853.3600000000001, 3890.17, 0.0, 896.81, 893.36, 1790.17, 20.0, 196.81, 373.36, 550.1700000000001, 10.0, 66.81, 223.35999999999999, 280.16999999999996, 0.0, 896.81, 1033.3600000000001, 1930.17, 0.0, 1236.81, 1233.3600000000001, 2470.17, 10.0, 366.81, 543.36, 900.1700000000001, 0.0, 56.81, -6.64, 50.17, 10.0, 66.81, 63.36, 120.17, 0.0, 536.81, 353.36, 890.1700000000001, 10.0, 66.81, 63.36, 120.17, 10.0, 46.81, 43.36, 80.17, 10.0, 186.81, 203.36, 380.17, 20.0, 76.81, 73.36, 130.17000000000002, 20.0, 56.81, 33.36, 70.17, 0.0, 356.81, 213.36, 570.1700000000001, 0.0, 896.81, 773.36, 1670.17, 0.0, 1236.81, 893.36, 2130.17, 20.0, 76.81, 113.36, 170.17000000000002, 10.0, 46.81, 183.35999999999999, 220.17, 0.0, 556.81, 753.36, 1310.17, 0.0, 356.81, 533.36, 890.1700000000001, 10.0, 566.81, 763.36, 1320.17, 0.0, 36.81, 33.36, 70.17, 10.0, 46.81, 23.36, 60.17, 0.0, 56.81, 53.36, 110.17, 10.0, 186.81, 203.35999999999999, 380.16999999999996, 0.0, -3.19, 53.36, 50.17, 0.0, 216.81, 293.36, 510.17, 10.0, 46.81, 63.36, 100.17, 10.0, 226.81, 303.36, 520.1700000000001, 10.0, 46.81, 43.36, 80.17, 10.0, 186.81, 203.36, 380.17, 10.0, 66.81, 63.36, 120.17, 30.0, 66.81, 43.36, 80.17),dtype=torch.float64)
    amplitudes=torch.rand(energy.shape,generator=generator,dtype=torch.float64)
    probs=amplitudes.square()
    return [probs/probs.sum(),energy]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        probabilities,energies=inputs
        alpha=self.profile['alpha']
        if alpha==1.0:
            return (probabilities*energies).sum()
        prob_order=probabilities.argsort(stable=True)
        order=prob_order[energies[prob_order].argsort(stable=True)]
        p=probabilities[order]
        e=energies[order]
        running=p.cumsum(0)
        include=torch.cat((running.new_zeros(1),running[:-1]))<alpha
        subtotal=(p*include).sum()
        cutoff=include.sum().clamp_max(len(e)-1).reshape(1)
        return ((p*e*include).sum()+e[cutoff].squeeze()*(alpha-subtotal))/alpha
