"""
ParallelVarPatchEmbed - ClimaX-v2 多变量并行 Patch Embedding：
用一次 grouped conv 处理所有天气变量，替代 V 次独立 conv。

From: src/climax/parallelpatchembed.py:ParallelVarPatchEmbed.forward (line 61-75)
      trace 热点对应: module::model.token_embeds [ParallelVarPatchEmbed]
      + aten::conv2d (groups=V) shape [[4,96,128,256],[98304,1,4,4],[98304]]

Core operation:
  1. 从 proj_weights (max_vars, D, 1, p, p) 选 V 个变量并 flatten(0,1) -> (V*D, 1, p, p)
  2. F.conv2d(x, weights, biases, groups=V, stride=p)  # 一次 grouped conv
     x: (B, V, H, W) -> (B, V*D, H/p, W/p)
  3. reshape (B, V, D, H/p, W/p) -> flatten(3) (B, V, D, L) -> transpose(2,3) (B, V, L, D)

Notes:
  - 这是 ClimaX-v2 (NewClimaX) 的 parallel_patch_embed=True 分支，与 v1 的 serial
    版本（MultiVarPatchEmbedSerial，48 次独立 conv）是同一计算的不同实现：
    v2 用一次 grouped conv 替代 V 次独立 conv launch，是 v1 的"融合"对应物。
  - 真实配置 V=96, H=128, W=256, patch=4, D=1024 -> L=2048 (1.40625deg, DINOv2-ViT-L)。
  - 源代码 from timm.models.layers.helpers import to_2tuple —— 这里内联为
    `_to_2tuple` (int -> (int, int))，去掉 timm 依赖。
  - 源代码 self.norm 默认为 nn.Identity（norm_layer=None），删除（skill §9.4）。
  - 源代码支持 vars=None 用 range(max_vars)；真实运行 vars=所有 96 变量按序，
    这里直接用全部 proj_weights（vars=range(max_vars)），与真实执行一致。
  - reset_parameters 用 kaiming_uniform_ 对齐源码。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

B = 4
V = 96
H = 128
W = 256
PATCH = 4
D = 1024


def _to_2tuple(x):
    return (x, x) if isinstance(x, int) else tuple(x)


def parallel_var_patch_embed(x, proj_weights, proj_biases, patch_size):
    """Functional core。

    x:            (B, V, H, W)
    proj_weights: (V, D, 1, p, p)
    proj_biases:  (V, D)
    返回: (B, V, L, D)  其中 L = (H/p) * (W/p)
    """
    B_, V_, H_, W_ = x.shape
    p = _to_2tuple(patch_size)
    # (V, D, 1, p, p) -> (V*D, 1, p, p)  对应 grouped conv 的 weight 布局
    weights = proj_weights.flatten(0, 1)
    biases = proj_biases.flatten(0, 1)

    # 一次 grouped conv: groups=V, 每组 D 个输出通道
    proj = F.conv2d(x, weights, biases, groups=V_, stride=p)  # (B, V*D, H/p, W/p)
    # 拆 V*D -> (V, D)，再 flatten 空间维 + transpose 把 channel 维放最后
    proj = proj.reshape(B_, V_, D, proj.shape[-2], proj.shape[-1])
    proj = proj.flatten(3).transpose(2, 3)  # (B, V, L, D)
    return proj


class Model(nn.Module):
    def __init__(self, max_vars, img_size, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.max_vars = max_vars
        self.embed_dim = embed_dim
        self.proj_weights = nn.Parameter(
            torch.empty(max_vars, embed_dim, 1, patch_size, patch_size))
        self.proj_biases = nn.Parameter(torch.empty(max_vars, embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        for idx in range(self.max_vars):
            nn.init.kaiming_uniform_(self.proj_weights[idx], a=math.sqrt(5))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.proj_weights[idx])
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.proj_biases[idx], -bound, bound)

    def forward(self, x):
        return parallel_var_patch_embed(x, self.proj_weights, self.proj_biases,
                                        self.patch_size)


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, V, H, W, dtype=torch.float32)]


def get_init_inputs():
    # 顺序与 Model.__init__ 一致: max_vars, img_size, patch_size, embed_dim
    return [V, (H, W), PATCH, D]
