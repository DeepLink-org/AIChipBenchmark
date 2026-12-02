"""windowed_solvent_accessible_area standalone KernelSwift-style benchmark.

Reference of the relative accessibility normalization and reflected-window mean after DSSP, using synthetic per-residue input areas.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'residues-128': {'n': 128, 'window': 25}, 'residues-1024': {'n': 1024, 'window': 25}}
DEFAULT_PROFILE = 'residues-128'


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
    n = profile["n"]
    max_area = torch.tensor([129.0, 167.0, 193.0, 195.0, 224.0, 274.0])
    ceilings = max_area[torch.randint(len(max_area), (4, n), generator=generator)]
    observed = (torch.rand(4, n, generator=generator) * ceilings * 1.15).round()
    return [observed, ceilings]





class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        absolute, maximum = inputs
        relative = (absolute / maximum).clamp(max=1)
        half = self.profile["window"] // 2
        padded = torch.nn.functional.pad(relative.unsqueeze(1), (half, half), mode="reflect")
        return torch.nn.functional.avg_pool1d(padded, self.profile["window"], stride=1).squeeze(1)
