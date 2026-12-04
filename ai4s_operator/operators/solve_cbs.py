# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""solve_cbs

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/solvers/cbs.py#L244
Profile source: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindFlow/applications/cfd/acoustic/config_2d.yaml
The 2D acoustic solver’s convergent Born update block, including wave-number conversion, PML and mirror padding of the velocity model, automatic epsilon, and the default 20 iterations per call. Keeps 16 m spacing, 60 padding cells, alpha 1 and ramp-up 12 from the published application configuration. Uses a deterministic synthetic 64x64 velocity field in place of the external velocity dataset, and the first frequency of the official time grid. The application’s outer frequency loop, residual-controlled solve and time-domain conversion are outside this boundary.
"""

from __future__ import annotations

import torch
from torch import nn
import math
from torch.nn import functional as F

PROFILES = {'acoustic2d-first-frequency': {'side': 64, 'pml': 60, 'dx': 16.0, 'nt': 300, 'dt': 0.02, 'rampup': 12, 'iterations': 20}}
DEFAULT_PROFILE = 'acoustic2d-first-frequency'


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
    axis=torch.linspace(-1,1,p['side'])
    velocity=2200+450*torch.exp(-8*(axis[:,None].square()+axis[None,:].square()))
    source=torch.zeros_like(velocity)
    source[p['side']//2,p['side']//2]=1
    omega=torch.tensor(2*math.pi/(p['dt']*p['nt']))
    return [velocity,source,omega]


def mirrored(value, limit, pad):
    alpha=torch.arange(pad,device=value.device,dtype=value.dtype)/(pad-1)
    for dim in (-1,-2):
        moved=value.movedim(dim,-1)
        front=moved[...,:pad].flip(-1)*alpha+limit*(1-alpha)
        back=moved[...,-pad:].flip(-1)*alpha.flip(-1)+limit*(1-alpha.flip(-1))
        value=torch.cat((front,moved,back),dim=-1).movedim(-1,dim)
    return value


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        p=self.profile
        n=p['side']+2*p['pml']
        frequency=(2*math.pi*torch.fft.fftfreq(n)).square()
        self.register_buffer('p_squared',frequency[:,None]+frequency[None,:])
        i=torch.arange(n,dtype=torch.float32)
        distance=(p['pml']-i-0.5).clamp_min(0)+(i-(n-p['pml'])+0.5).clamp_min(0)
        r=(distance[:,None].square()+distance[None,:].square()).sqrt()
        self.register_buffer('distance',r)
        self.register_buffer('interior',(distance[:,None]==0)&(distance[None,:]==0))

    def parameters_for_iteration(self, velocity, source, omega):
        profile=self.profile
        pad=profile['pml']
        c_star=velocity/(profile['dx']*omega)
        wave=c_star.reciprocal()
        upper,lower=wave.amax(),wave.amin()
        homogeneous=(upper.square()+lower.square())/2
        rhs=F.pad(source/c_star.square(),(pad,)*4)
        extended=mirrored(wave,upper,pad)
        d=self.distance.to(velocity)
        ramp=profile['rampup']
        taper=d.pow(ramp-1)/(math.factorial(ramp)*sum(d.pow(i)/math.factorial(i) for i in range(ramp+1)))
        mean_square=torch.where(self.interior,F.pad(wave.square(),(pad,)*4),(ramp-d)*taper+extended.square())
        attenuation=torch.where(self.interior,0,2*extended*d*taper)
        epsilon=((mean_square-homogeneous).square()+attenuation.square()).amax().sqrt()
        potential=torch.complex(mean_square-homogeneous,attenuation-epsilon)
        quasi=self.p_squared.to(velocity)-homogeneous
        green=torch.complex(quasi,epsilon.expand_as(quasi))/(quasi.square()+epsilon.square())
        return potential,green,rhs,epsilon

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        velocity, source, omega=inputs
        potential,green,rhs,eps=self.parameters_for_iteration(velocity,source,omega)
        u=torch.zeros_like(potential)
        for _ in range(self.profile['iterations']):
            corrected=torch.fft.ifft2(torch.fft.fft2(u*potential+rhs)*green)-u
            u=u+1j*potential*corrected/(eps+1e-8)
        return u.real,-u.imag
