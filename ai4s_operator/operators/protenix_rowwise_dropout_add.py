import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, p_drop=0.1, seed=1234):
        super().__init__()
        self.p_drop = p_drop
        self.seed = seed

    def forward(self, residual, x):
        # mask shared across the R (row) dim: shape [B, 1, C, D]
        B, R, C, D = x.shape
        g = torch.Generator().manual_seed(self.seed)
        rand = torch.rand(B, C, D, generator=g)
        keep = (rand >= self.p_drop).to(x.dtype).unsqueeze(1)
        return residual + x * keep / (1.0 - self.p_drop)

B, R, C, D = 8, 64, 256, 128
def get_init_inputs():
    return [0.1, 1234]
def get_inputs():
    g = torch.Generator().manual_seed(67)
    return [torch.randn(B, R, C, D, generator=g),
            torch.randn(B, R, C, D, generator=g)]
