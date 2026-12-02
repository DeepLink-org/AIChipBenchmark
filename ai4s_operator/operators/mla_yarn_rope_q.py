import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, lens):
        super().__init__()
        self.lens = lens

    def forward(self, q, cos_sin):
        # q: [total_tokens, H, qk+emb] bf16; cos_sin: [max_pos, emb]
        total, H, _ = q.shape
        emb = cos_sin.shape[1]
        half = emb // 2
        positions = torch.cat([torch.full((l,), i, dtype=torch.long) for i, l in enumerate(self.lens)])
        cs = cos_sin[positions].float()                     # [T, emb]
        cos_l, sin_l = cs[:, :half], cs[:, half:]           # [T, half]
        base = q.shape[-1] - emb
        x1 = q[:, :, base: base + emb: 2].float()           # interleaved pairs
        x2 = q[:, :, base + 1: base + emb: 2].float()
        out = q.clone()
        left = x1 * cos_l.unsqueeze(1) - x2 * sin_l.unsqueeze(1)
        right = x2 * cos_l.unsqueeze(1) + x1 * sin_l.unsqueeze(1)
        out[:, :, base: base + emb: 2] = left.to(q.dtype)
        out[:, :, base + 1: base + emb: 2] = right.to(q.dtype)
        return out

LENS, H, QK, EMB = [512, 1024, 2048, 1536], 32, 512, 64
def get_init_inputs():
    return [LENS]
def get_inputs():
    g = torch.Generator().manual_seed(71)
    total = sum(LENS)
    q = torch.randn(total, H, QK + EMB, generator=g).bfloat16() * 0.3
    cos_sin = torch.randn(max(LENS), EMB, generator=g)
    return [q, cos_sin]
