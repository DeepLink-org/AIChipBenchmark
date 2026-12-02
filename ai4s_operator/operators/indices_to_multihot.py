import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.num_experts = num_experts

    def forward(self, indices, probs):
        T, topk = indices.shape
        E = self.num_experts
        multihot = torch.zeros(T, E, dtype=torch.int32)
        prob_out = torch.zeros(T, E)
        pos_map = torch.full((T, E), -1, dtype=torch.int32)
        multihot.scatter_(1, indices.long(), 1)
        prob_out.scatter_(1, indices.long(), probs)
        pos_map.scatter_(1, indices.long(),
                         torch.arange(topk, dtype=torch.int32).unsqueeze(0).expand(T, topk))
        return multihot, prob_out, pos_map

T, E, TOPK = 16384, 256, 8
def get_init_inputs():
    return [E]
def get_inputs():
    g = torch.Generator().manual_seed(73)
    idx = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(T)])
    probs = torch.rand(T, TOPK, generator=g)
    return [idx, probs]
