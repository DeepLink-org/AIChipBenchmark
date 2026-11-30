"""Portable NumPy archives for array pytrees; no pickle or PyTorch dependency."""
import hashlib
import json
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_tree(path, tree):
    import numpy as np
    arrays = {}
    def encode(value):
        if isinstance(value, (np.ndarray, np.generic)):
            key = f"array_{len(arrays)}"
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError("object arrays cannot be stored in golden archives")
            if array.dtype.name == "bfloat16":
                raise TypeError("golden archives must contain portable FP32/FP64 arrays, not bfloat16")
            arrays[key] = array
            return {"kind": "array", "key": key}
        if isinstance(value, dict):
            if not all(isinstance(k, str) for k in value):
                raise TypeError("only string dictionary keys are supported")
            return {"kind": "dict", "items": [[k, encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"kind": "tuple" if isinstance(value, tuple) else "list", "items": [encode(v) for v in value]}
        if value is None or isinstance(value, (str, bool, int, float)):
            return {"kind": "scalar", "value": value}
        raise TypeError(f"unsupported golden leaf: {type(value)}")
    encoded = encode(tree)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays["__tree__"] = np.asarray(json.dumps(encoded, ensure_ascii=False, allow_nan=False))
    with path.open("wb") as stream:
        np.savez(stream, **arrays)


def load_tree(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        def decode(node):
            kind = node["kind"]
            if kind == "array":
                return archive[node["key"]]
            if kind == "dict":
                return {k: decode(v) for k, v in node["items"]}
            if kind in ("tuple", "list"):
                values = [decode(v) for v in node["items"]]
                return tuple(values) if kind == "tuple" else values
            if kind == "scalar":
                return node["value"]
            raise ValueError(f"unknown archive node: {kind}")
        return decode(json.loads(str(archive["__tree__"])))
