"""
VarAggCrossAttention - ClimaX 变量聚合交叉注意力：把 V 个天气变量 token
聚合为单一 token 流的可学习查询交叉注意力。

From: src/climax/arch.py:ClimaX.aggregate_variables (方法，line 185-198)
      trace 热点对应: module::model.var_agg [MultiheadAttention] (方法内部调用的子模块)

Core operation:
  1. x: (B, V, L, D) -> permute -> (B, L, V, D) -> flatten(B*L, V, D) 作为 K/V
  2. var_query: (1, 1, D) -> expand -> (B*L, 1, D) 作为 Q
  3. 拆分 in_proj_weight 为 q/k/v 三段，分别线性投影 Q/K/V
  4. scaled_dot_product_attention (1 query token 对 V 个 key token)
  5. out_proj -> reshape 回 (B, L, D)

Notes:
  - 源代码用 nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)；
    这里展开成显式 in_proj/out_proj 张量 + F.scaled_dot_product_attention，
    只依赖 torch，行为等价。
  - 真实配置 embed_dim=1024, num_heads=16, V=48, L=512 (32x64 网格 patch=2)。
  - 这是 ClimaX 最显著的单模块热点（profile 占 23%），且是天气模型特有的
    "多变量聚合"步骤：每个空间 patch 有 V 个变量 token，需先聚合成单 token
    流再喂给标准 ViT backbone。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

B = 16
V = 48
L = 512
D = 1024
NUM_HEADS = 16


def var_agg_cross_attention(x, var_query, in_proj_weight, in_proj_bias,
                            out_weight, out_bias, num_heads):
    """Functional core。所有输入都是显式 tensor。

    x:              (B, V, L, D)  - 每个空间 patch 的 V 个变量 token
    var_query:      (1, 1, D)     - 可学习查询
    in_proj_weight: (3*D, D)      - MHA 的 packed q/k/v 投影权重
    in_proj_bias:   (3*D,)
    out_weight:     (D, D)        - out_proj.weight
    out_bias:       (D,)
    返回: (B, L, D)
    """
    b, v, l, d = x.shape
    head_dim = d // num_heads

    # (B, V, L, D) -> (B, L, V, D) -> (B*L, V, D)  作为 K/V
    kv = x.permute(0, 2, 1, 3).reshape(b * l, v, d)
    # (1, 1, D) -> repeat_interleave -> (B*L, 1, D)  作为 Q（与源码一致用 repeat_interleave）
    q = var_query.repeat_interleave(b * l, dim=0)

    # 拆 packed in_proj 为 q/k/v 三段
    w_q, w_k, w_v = in_proj_weight.split(d, dim=0)
    b_q, b_k, b_v = in_proj_bias.split(d, dim=0)
    q = F.linear(q, w_q, b_q)
    k = F.linear(kv, w_k, b_k)
    v_proj = F.linear(kv, w_v, b_v)

    def split_heads(t):
        return t.reshape(t.shape[0], t.shape[1], num_heads, head_dim).transpose(1, 2)

    q = split_heads(q)            # (B*L, num_heads, 1, head_dim)
    k = split_heads(k)            # (B*L, num_heads, V, head_dim)
    v_proj = split_heads(v_proj)  # (B*L, num_heads, V, head_dim)

    attn = F.scaled_dot_product_attention(q, k, v_proj)  # (B*L, num_heads, 1, head_dim)
    attn = attn.transpose(1, 2).reshape(b * l, 1, d)     # (B*L, 1, D)

    out = F.linear(attn, out_weight, out_bias)           # (B*L, 1, D)
    return out.reshape(b, l, d)                          # (B, L, D)


class Model(nn.Module):
    def __init__(self, embed_dim, num_heads, num_vars, seq_len):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_vars = num_vars
        self.seq_len = seq_len

        self.var_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_weight = nn.Parameter(torch.empty(embed_dim, embed_dim))
        self.out_bias = nn.Parameter(torch.empty(embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.var_query, std=0.02)
        nn.init.trunc_normal_(self.in_proj_weight, std=0.02)
        nn.init.zeros_(self.in_proj_bias)
        nn.init.trunc_normal_(self.out_weight, std=0.02)
        nn.init.zeros_(self.out_bias)

    def forward(self, x):
        return var_agg_cross_attention(
            x, self.var_query, self.in_proj_weight, self.in_proj_bias,
            self.out_weight, self.out_bias, self.num_heads)


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(B, V, L, D, dtype=torch.float32)]


def get_init_inputs():
    # 顺序与 Model.__init__ 一致: embed_dim, num_heads, num_vars, seq_len
    return [D, NUM_HEADS, V, L]
