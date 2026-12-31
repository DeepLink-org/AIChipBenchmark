"""The calibrated CUDA Graph performance profile and input identity checks."""

import hashlib
import json
from pathlib import Path


TABLE_PATH = Path(__file__).with_name("fixed_graph_repeats.json")
FORWARD_TABLE_PATH = TABLE_PATH.with_name("fixed_graph_repeats_forward.json")


def load_fixed_graph_table(with_backward=True):
    path = TABLE_PATH if with_backward else FORWARD_TABLE_PATH
    if not path.is_file():
        raise ValueError(f"missing fixed Graph table: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_fixed_graph_options(args, profile):
    if (args.dtype, args.with_backward, args.seed) != (
            profile["dtype"], profile["with_backward"], profile["seed"]):
        scope = "with --with-backward" if profile["with_backward"] else "without --with-backward"
        raise ValueError(f"the fixed Graph table requires --dtype fp32 --seed 42 {scope}")
    if (args.warmup, args.iterations, args.warmup_seconds) != (
            profile["warmup"], profile["iterations"], 0):
        raise ValueError("the fixed Graph table requires --warmup 20 --iterations 100")
    if args.graph_fallback != "error":
        raise ValueError("the fixed Graph table requires --graph-fallback error")


def case_fingerprint(case):
    """Hash CPU input and initial model state independently of torch.save format."""
    import torch

    digest = hashlib.sha256()

    def header(value):
        digest.update(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode() + b"\0")

    def visit(value):
        if isinstance(value, torch.Tensor):
            header(["tensor", str(value.dtype), list(value.shape), list(value.stride())])
            data = value.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
            digest.update(memoryview(data.numpy()))
        elif isinstance(value, dict):
            header(["dict", len(value)])
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple)):
            header([type(value).__name__, len(value)])
            for item in value:
                visit(item)
        else:
            header(["scalar", value])

    visit(case)
    return digest.hexdigest()
