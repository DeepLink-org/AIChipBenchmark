"""
SWIN shift with attention masks stored as plain tensor attributes.

Single-class version extracted from SWINShiftNoBuffer.py.
"""

import torch
import torch.nn as nn
from torch import Tensor


class Model(nn.Module):
    """Shift local/global patch tokens and keep masks outside module buffers."""

    def __init__(
        self,
        mu_shape: tuple[int, int],
        global_shape: tuple[int, int],
        local_shape: tuple[int, int],
        patch_shape: tuple[int, int],
        n_context_tokens: int = 2,
    ) -> None:
        super().__init__()
        self._shifted = False

        self._mu_shape = ms = mu_shape
        self._g_shape = gs = global_shape
        self._l_shape = ls = local_shape
        self._p_shape = ps = patch_shape
        self._lat_patch = (gs[0], ls[0], gs[1], ls[1])
        self._n_context_tokens = n_context_tokens

        self._g_shift_to = tuple(int(0.5 * x / p) for x, p in zip(ms, ps))
        self._g_shift_from = tuple(-int(0.5 * x / p) for x, p in zip(ms, ps))

        nglobal = global_shape[0] * global_shape[1]
        nlocal = local_shape[0] * local_shape[1] + self._n_context_tokens

        lm = torch.ones((nglobal, 1, nlocal, nlocal), dtype=bool)
        mwidth = int(0.5 * local_shape[1]) * local_shape[0]
        lm[
            : gs[1],
            :,
            self._n_context_tokens : mwidth + self._n_context_tokens,
            self._n_context_tokens : mwidth + self._n_context_tokens,
        ] = False
        self.local_mask = lm

        gm = torch.ones((nlocal, 1, nglobal, nglobal), dtype=bool)
        gm[: int(0.5 * ls[1]) * ls[0], :, : gs[1], : gs[1]] = False
        self.global_mask = gm

    @torch.no_grad()
    def reset(self) -> None:
        self._shifted = False

    def _to_grid_global(self, x: Tensor) -> Tensor:
        nbatch, *other = x.shape
        y1 = x.view(nbatch, *self._g_shape, *self._l_shape, -1)
        y2 = y1.permute(0, 5, 1, 3, 2, 4).contiguous()

        s = y2.shape
        return y2.view((nbatch, -1, s[2] * s[3], s[4] * s[5]))

    def _to_grid_local(self, x: Tensor) -> Tensor:
        x = x.transpose(2, 1).contiguous()
        return self._to_grid_global(x)

    def _from_grid_global(self, x: Tensor) -> Tensor:
        nbatch, *other = x.shape
        z1 = x.view(nbatch, -1, *self._lat_patch)
        z2 = z1.permute(0, 2, 4, 3, 5, 1).contiguous()

        s = z2.shape
        return z2.view(nbatch, s[1] * s[2], s[3] * s[4], -1)

    def _from_grid_local(self, x: Tensor) -> Tensor:
        x = self._from_grid_global(x)
        return x.transpose(2, 1).contiguous()

    def _shift(self, x: Tensor) -> Tensor:
        shift = self._g_shift_from if self._shifted else self._g_shift_to
        x_shifted = torch.roll(x, shift, (-2, -1))

        self._shifted = not self._shifted
        return x_shifted

    def _sep_lt(self, x: Tensor) -> tuple[Tensor, Tensor]:
        lt_it = x[:, : self._n_context_tokens, :, :]
        x_stripped = x[:, self._n_context_tokens :, :, :]
        return lt_it, x_stripped

    def forward(self, data: Tensor) -> tuple[Tensor, dict[bool, Tensor | None]]:
        lt, x = self._sep_lt(data)

        if self.local_mask.device != x.device:
            self.local_mask = self.local_mask.to(device=x.device)
        if self.global_mask.device != x.device:
            self.global_mask = self.global_mask.to(device=x.device)

        x_grid = self._to_grid_local(x)
        x_shifted = self._shift(x_grid)
        x_patched = self._from_grid_local(x_shifted)

        n_batch = x_grid.shape[0]
        local_rep = [n_batch] + [1] * (self.local_mask.ndim - 1)
        global_rep = [n_batch] + [1] * (self.global_mask.ndim - 1)

        if self._shifted:
            attn_mask = {
                True: self.local_mask.repeat(local_rep),
                False: self.global_mask.repeat(global_rep),
            }
        else:
            attn_mask = {True: None, False: None}

        return torch.cat((lt, x_patched), axis=1), attn_mask


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

B = 1
GLOBAL_SHAPE = (12, 18)
LOCAL_SHAPE = (15, 16)
MU_SHAPE = (30, 32)
PATCH_SHAPE = (2, 2)
N_CONTEXT_TOKENS = 0
DIM = 2560


def get_inputs():
    torch.manual_seed(42)
    nglobal = GLOBAL_SHAPE[0] * GLOBAL_SHAPE[1]
    nlocal = LOCAL_SHAPE[0] * LOCAL_SHAPE[1] + N_CONTEXT_TOKENS
    x = torch.randn(B, nlocal, nglobal, DIM)
    return [x]


def get_init_inputs():
    return [MU_SHAPE, GLOBAL_SHAPE, LOCAL_SHAPE, PATCH_SHAPE, N_CONTEXT_TOKENS]
