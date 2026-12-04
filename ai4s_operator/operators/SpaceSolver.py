# Copyright 2022 Huawei Technologies Co., Ltd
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

"""SpaceSolver

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/mindscience/solvers/cfd/space_solver/space_solver.py#L55
Profile source: https://www.clawpack.org/gallery/pyclaw/gallery/shocktube.html
Complete inviscid one-dimensional spatial right-hand side of the MindScience SpaceSolver using its WENO3 and Rusanov options. The official Clawpack Sod shock-tube initial condition supplies 800 cells, ideal-gas gamma 1.4 and extrapolated boundaries. Only the initial condition is borrowed from Clawpack; the numerical flux and divergence are from MindScience.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'clawpack-sod-800cells': {'cells': 800, 'gamma': 1.4, 'extent': 2.0}}
DEFAULT_PROFILE = 'clawpack-sod-800cells'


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
    left=torch.arange(p['cells'])<p['cells']//2
    density=torch.where(left,1.,0.125).double()
    pressure=torch.where(left,1.,0.1).double()
    zero=torch.zeros_like(density)
    return [torch.stack((density,zero,zero,zero,pressure/(p['gamma']-1)))]


def weno(a,b,c,right):
    if right:
        a,c=c,a
    a0=(1/3)/(1e-5+(b-a).square()).square()
    a1=(2/3)/(1e-5+(c-b).square()).square()
    return (a0*(-0.5*a+1.5*b)+a1*(0.5*b+0.5*c))/(a0+a1)


def euler_flux(u,gamma):
    density,momentum,_,_,energy=u
    velocity=momentum/density
    pressure=(gamma-1)*(energy-u[1:4].square().sum(dim=0)/(2*density))
    return torch.cat((momentum.unsqueeze(0),u[1:4]*velocity,u[4:5]*velocity+pressure.unsqueeze(0)*velocity),dim=0)+torch.stack((torch.zeros_like(pressure),pressure,torch.zeros_like(pressure),torch.zeros_like(pressure),torch.zeros_like(pressure))), velocity.abs()+(gamma*pressure/density).sqrt()


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        state,=inputs
        ghost=torch.cat((state[:,:1].expand(-1,2),state,state[:,-1:].expand(-1,2)),dim=-1)
        left=weno(ghost[:,:-3],ghost[:,1:-2],ghost[:,2:-1],False)
        right=weno(ghost[:,1:-2],ghost[:,2:-1],ghost[:,3:],True)
        gamma=self.profile['gamma']
        fl,sl=euler_flux(left,gamma)
        fr,sr=euler_flux(right,gamma)
        flux=(fl+fr-torch.maximum(sl,sr)*(right-left))*0.5
        return (flux[:,:-1]-flux[:,1:])*(self.profile['cells']/self.profile['extent'])
