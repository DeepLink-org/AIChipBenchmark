# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""windowed_solvent_accessible_area

Implementation: https://github.com/mindspore-ai/mindscience/blob/f6ab11f24b2bea6d98626c20ca240857b31c9dad/MindSPONGE/applications/AlphaFold3/alphafold3/model/confidences.py#L53
Profile source: https://github.com/biopython/biopython/blob/671c206e01faccda9e1d9e64b7b2d63d0055f12a/Tests/PDB/2BEG.dssp
The AlphaFold relative solvent-accessible area calculation at the DSSP-result boundary. The precomputed public DSSP fixture supplies the residue-wise areas and the upstream residue normalization table. The original 25-residue reflected average is included. Computing DSSP from atom coordinates is outside the timed tensor case.
"""

from __future__ import annotations

import torch
from torch import nn


PROFILES = {'official-dssp-output-window25': {'residues': 130, 'window': 25}}
DEFAULT_PROFILE = 'official-dssp-output-window25'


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
    data=torch.tensor(((120, 164.0), (98, 142.0), (64, 197.0), (102, 197.0), (39, 106.0), (76, 194.0), (26, 163.0), (89, 142.0), (45, 84.0), (42, 130.0), (141, 157.0), (108, 205.0), (30, 84.0), (57, 106.0), (160, 169.0), (78, 169.0), (18, 84.0), (77, 164.0), (109, 188.0), (127, 142.0), (27, 84.0), (53, 84.0), (76, 142.0), (140, 142.0), (107, 169.0), (110, 106.0), (100, 164.0), (45, 142.0), (9, 197.0), (35, 197.0), (6, 106.0), (40, 194.0), (0, 163.0), (50, 142.0), (0, 84.0), (31, 130.0), (55, 157.0), (2, 205.0), (1, 84.0), (28, 106.0), (93, 169.0), (0, 169.0), (25, 84.0), (7, 164.0), (106, 188.0), (8, 142.0), (19, 84.0), (5, 84.0), (26, 142.0), (12, 142.0), (62, 169.0), (65, 106.0), (90, 164.0), (44, 142.0), (11, 197.0), (52, 197.0), (5, 106.0), (37, 194.0), (1, 163.0), (35, 142.0), (0, 84.0), (47, 130.0), (74, 157.0), (3, 205.0), (7, 84.0), (30, 106.0), (95, 169.0), (0, 169.0), (28, 84.0), (9, 164.0), (94, 188.0), (5, 142.0), (19, 84.0), (0, 84.0), (34, 142.0), (13, 142.0), (69, 169.0), (65, 106.0), (51, 164.0), (54, 142.0), (10, 197.0), (43, 197.0), (5, 106.0), (43, 194.0), (2, 163.0), (39, 142.0), (0, 84.0), (46, 130.0), (63, 157.0), (1, 205.0), (8, 84.0), (27, 106.0), (89, 169.0), (0, 169.0), (26, 84.0), (7, 164.0), (85, 188.0), (7, 142.0), (17, 84.0), (0, 84.0), (43, 142.0), (23, 142.0), (77, 169.0), (71, 106.0), (162, 164.0), (135, 142.0), (93, 197.0), (115, 197.0), (30, 106.0), (111, 194.0), (63, 163.0), (127, 142.0), (20, 84.0), (99, 130.0), (131, 157.0), (31, 205.0), (11, 84.0), (63, 106.0), (168, 169.0), (61, 169.0), (54, 84.0), (30, 164.0), (152, 188.0), (14, 142.0), (56, 84.0), (1, 84.0), (90, 142.0), (35, 142.0), (138, 169.0), (89, 106.0)),dtype=torch.float64)
    return [data[:,0].contiguous(),data[:,1].contiguous()]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)
        pass

    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        area,max_area=inputs
        window=self.profile['window']
        half=(window-1)//2
        values=(area/max_area).clamp(max=1.0)
        positions=torch.arange(-half,values.numel()+half,device=values.device)
        if values.numel()>1:
            period=2*(values.numel()-1)
            folded=positions.remainder(period)
            positions=torch.minimum(folded,period-folded)
        else:
            positions=torch.zeros_like(positions)
        return values[positions].unfold(0,window,1).mean(-1)
