"""
MultiVarPatchEmbedSerial - ClimaX 多变量逐变量 Patch Embedding：
对每个天气变量独立做 Conv2d patch tokenize，再沿变量维 stack。

From: src/climax/arch.py:ClimaX.forward_encoder (serial branch, line 210-215)
      trace 热点对应: module::model.token_embeds.0..47 [PatchEmbed] + .proj [Conv2d] + aten::stack

Core operation:
  对 V 个变量中的每一个 i:
    1. 取 x[:, i:i+1, :, :]  (B, 1, H, W)
    2. F.conv2d(stride=patch) -> (B, D, H/p, W/p)
    3. flatten(2).transpose(1, 2) -> (B, L, D)
  4. torch.stack(embeds, dim=1) -> (B, V, L, D)

Notes:
  - 源代码用 timm.models.vision_transformer.PatchEmbed（Conv2d + flatten + transpose +
    可选 norm，这里 norm=None）；这里只依赖 torch，把 PatchEmbed 展开成
    F.conv2d + flatten + transpose，行为等价。
  - 真实配置 V=48, H=32, W=64, patch=2, D=1024 -> L=512。
  - 真实运行路径是 serial 分支（pretrained checkpoint 里 token_embeds.0..47
    是 48 个独立 PatchEmbed），不是 parallel 分支。
  - 融合机会：48 个独立 conv launch + flatten/transpose 中间张量可融合为
    单个 grouped conv（仓库里 ParallelVarPatchEmbed 就是干这个，但预训练
    权重走的是 serial 路径）。本样本忠实抽取 serial 版本以供 benchmark。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

B = 16
V = 48
H = 32
W = 64
PATCH = 2
D = 1024


def multi_var_patch_embed_serial(x, weights, biases, patch_size):
    """Functional core。

    x:        (B, V, H, W)
    weights:  (V, D, 1, patch, patch)
    biases:   (V, D)
    返回: (B, V, L, D)  其中 L = (H/patch) * (W/patch)
    """
    B_, V_, H_, W_ = x.shape
    embeds = []
    for i in range(V_):
        e = F.conv2d(x[:, i:i + 1, :, :], weights[i], biases[i], stride=patch_size)
        e = e.flatten(2).transpose(1, 2)  # (B, L, D)
        embeds.append(e)
    return torch.stack(embeds, dim=1)  # (B, V, L, D)


class Model(nn.Module):
    def __init__(self, num_vars, in_chans, embed_dim, patch_size, img_size):
        super().__init__()
        self.patch_size = patch_size
        # 每个变量一个独立的 Conv2d 权重，stack 成 (V, D, 1, p, p) / (V, D)
        self.weights = nn.Parameter(torch.empty(num_vars, embed_dim, in_chans,
                                                patch_size, patch_size))
        self.biases = nn.Parameter(torch.empty(num_vars, embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.weights.shape[0]):
            nn.init.kaiming_uniform_(self.weights[i], a=5 ** 0.5)
        nn.init.zeros_(self.biases)

    def forward(self, x):
        return multi_var_patch_embed_serial(x, self.weights, self.biases, self.patch_size)


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, V, H, W, dtype=torch.float32)]


def get_init_inputs():
    # 顺序与 Model.__init__ 一致: num_vars, in_chans, embed_dim, patch_size, img_size
    return [V, 1, D, PATCH, (H, W)]
