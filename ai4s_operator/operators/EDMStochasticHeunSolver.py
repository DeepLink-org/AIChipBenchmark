"""EDMStochasticHeunSolver standalone KernelSwift-style benchmark.

Default EDM schedule, externally supplied noise for deterministic comparison, and a synthetic right-hand side.
Input profiles are synthetic and sized for functional checks.
"""

import torch
from torch import nn



PROFILES = {'field-24': {'side': 24, 'churn': 0.25}, 'field-64': {'side': 64, 'churn': 0.1}}
DEFAULT_PROFILE = 'field-24'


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
    d = profile["side"]
    field = torch.randn((2, 3, d, d), generator=generator)
    noise = torch.randn(field.shape, generator=generator)
    start = torch.tensor((0.9, 0.4)).reshape(2, 1, 1, 1)
    end = torch.tensor((0.55, 0.0)).reshape_as(start)
    return [field, noise, start, end]


def denoiser(field, time):
    return -field / (1 + time.square())


class Model(nn.Module):
    def __init__(self, profile=None):
        super().__init__()
        self.profile = get_profile() if profile is None else dict(profile)


    @classmethod
    def from_profile(cls, profile_name=None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, *inputs):
        field, noise, start, end = inputs
        t_hat = (1 + self.profile["churn"]) * start
        x_hat = field + (t_hat.square() - start.square()).clamp_min(0).sqrt() * noise
        h = end - t_hat
        rhs = denoiser(x_hat, t_hat)
        predict = x_hat + h * rhs
        prime_t = torch.where(end == 0, t_hat, end)
        rhs_prime = denoiser(predict, prime_t)
        return torch.where(end == 0, predict, x_hat + 0.5 * h * (rhs + rhs_prime))
