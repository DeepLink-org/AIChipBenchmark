import math
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, q, k, v, bias1, bias2):
        # q/k/v: [B, N, S, H, D]; bias1: [B, N, 1, 1, S]; bias2: [B, 1, H, S, S]
        B, N, S, H, D = q.shape
        scale = 1.0 / math.sqrt(D)
        qf = q.float().permute(0, 1, 3, 2, 4)   # [B,N,H,S,D]
        kf = k.float().permute(0, 1, 3, 2, 4)
        vf = v.float().permute(0, 1, 3, 2, 4)
        logits = torch.einsum("bnhsd,bnhtd->bnhst", qf, kf) * scale
        logits = logits + bias1.float() + bias2.float()
        p = logits.softmax(-1)
        o = torch.einsum("bnhst,bnhtd->bnhsd", p, vf)
        m = torch.log2(torch.exp(logits - logits.max(-1, keepdim=True).values).sum(-1))             + logits.max(-1).values / math.log(2)
        return o.permute(0, 1, 3, 2, 4).to(q.dtype), m.permute(0, 1, 3, 2)

B, N, S, H, D = 1, 4, 256, 8, 64
def get_init_inputs():
    return []
def get_inputs():
    g = torch.Generator().manual_seed(61)
    q = torch.randn(B, N, S, H, D, generator=g) * 0.2
    k = torch.randn(B, N, S, H, D, generator=g) * 0.2
    v = torch.randn(B, N, S, H, D, generator=g) * 0.2
    bias1 = (torch.rand(B, N, 1, 1, S, generator=g) > 0.5).float() * -1.0
    bias2 = torch.randn(B, 1, H, S, S, generator=g) * 0.1
    return [q, k, v, bias1, bias2]
