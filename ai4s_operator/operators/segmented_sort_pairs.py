"""
segmented_sort_pairs operator (Warp segmented_sort_pairs).

Per-segment stable key-value pair sorting over batched physical cell/bucket
segments: encodes (segment_id, key) into a collision-free composite integer key
and stably permutes associated floating-point particle/contact payloads within
each segment boundary.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROFILES = {
    "segments_medium": {
        "num_segments": 256,
        "num_items": 65536,
        "value_dim": 4,
    },
    "segments_large": {
        "num_segments": 512,
        "num_items": 131072,
        "value_dim": 4,
    },
}

DEFAULT_PROFILE = "segments_medium"


def get_profile(profile_name: str | None = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected one of {list(PROFILES)}")
    return dict(PROFILES[name])


def get_init_inputs(profile_name: str | None = None) -> list:
    return [1 << 20]


def get_inputs(profile_name: str | None = None) -> list[torch.Tensor]:
    cfg = get_profile(profile_name)
    gen = torch.Generator(device="cpu").manual_seed(42)

    n = cfg["num_items"]
    s = cfg["num_segments"]
    # Contiguous irregular segment assignments sorted by segment_id
    seg_raw = torch.randint(0, s, (n,), generator=gen, dtype=torch.int64)
    segment_ids, _ = torch.sort(seg_raw)
    keys = torch.randint(0, 1 << 20, (n,), generator=gen, dtype=torch.int64)
    values = torch.randn(n, cfg["value_dim"], generator=gen, dtype=torch.float32)
    return [segment_ids, keys, values]


class Model(nn.Module):
    def __init__(self, key_stride: int = 1 << 20) -> None:
        super().__init__()
        self.key_stride = int(key_stride)

    @classmethod
    def from_profile(cls, profile_name: str | None = None) -> "Model":
        return cls(*get_init_inputs(profile_name))

    def forward(
        self,
        segment_ids: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        composite = segment_ids * self.key_stride + keys
        _, perm = torch.sort(composite, dim=0, stable=True)
        sorted_values = values[perm]
        sorted_keys = keys[perm]
        return sorted_values.contiguous(), sorted_keys.contiguous()
