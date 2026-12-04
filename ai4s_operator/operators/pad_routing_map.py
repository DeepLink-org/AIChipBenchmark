import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, pad_multiple=8):
        super().__init__()
        self.pad_multiple = pad_multiple

    def forward(self, routing_map):
        num_ones = routing_map.sum(dim=1, keepdim=True)
        rem = num_ones % self.pad_multiple
        num_to_pad = torch.where(rem != 0, self.pad_multiple - rem, torch.zeros_like(rem))
        is_zero = (routing_map == 0).to(torch.int32)
        zero_ranks = torch.cumsum(is_zero, dim=1)
        flip = (zero_ranks <= num_to_pad) & (routing_map == 0)
        return torch.where(flip, torch.ones_like(routing_map), routing_map)

E, T = 128, 8192
def get_init_inputs():
    return [8]
def get_inputs():
    g = torch.Generator().manual_seed(59)
    x = (torch.rand(E, T, generator=g) > 0.8).to(torch.int32)
    return [x]
