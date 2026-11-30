#!/usr/bin/env python3
"""Discover files with real JAX imports; comments do not affect classification."""
import argparse
import ast
import json
from pathlib import Path


def imports_jax(path):
    tree = ast.parse(path.read_text(errors="ignore"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "jax" or a.name.startswith("jax.") for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module == "jax" or (node.module or "").startswith("jax.")):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-dir", type=Path, default=Path(__file__).resolve().parents[1] / "operators")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "operator_files.txt")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent / "operator_manifest.json")
    args = parser.parse_args()
    root = args.operator_dir.resolve()
    files = sorted(p.name for p in root.glob("*.py") if imports_jax(p))
    if not files:
        parser.error("no JAX operator files found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(files) + "\n")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"framework": "jax", "operator_dir": str(root), "count": len(files), "files": files}, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(files)} JAX files")


if __name__ == "__main__":
    main()
