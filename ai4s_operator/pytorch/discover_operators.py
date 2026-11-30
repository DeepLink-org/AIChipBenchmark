#!/usr/bin/env python3
"""Generate a manifest of operator files that do not import JAX."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def imports_jax(path: Path) -> bool:
    tree = ast.parse(path.read_text(errors="ignore"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "jax" or alias.name.startswith("jax.") for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "jax" or module.startswith("jax."):
                return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--operator-dir", type=Path, default=script_dir.parent / "operators")
    parser.add_argument("--output", default=script_dir / "operator_files.txt", type=Path)
    parser.add_argument("--manifest", default=script_dir / "operator_manifest.json", type=Path)
    args = parser.parse_args()

    root = args.operator_dir.resolve()
    files = []
    for path in sorted(root.glob("*.py")):
        if not imports_jax(path):
            files.append(path)

    if not files:
        parser.error("no PyTorch operator files found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{p.name}\n" for p in files))
    manifest = {
        "framework": "pytorch",
        "operator_dir": str(root),
        "count": len(files),
        "files": [p.name for p in files],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(files)} non-JAX files to {args.output}")


if __name__ == "__main__":
    main()
