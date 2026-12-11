# accuracy_baseline — CPU FP64 canonical golden

Precision-alignment reference for AI4S operators. The golden is computed on a
**CPU** (FP64), not on any GPU. It is generated once and reused across GPU chips
so that every chip is graded against the same reference (cross-chip comparability).

## Layout

```
accuracy_baseline/
├── manifest.json                 # tracked: op -> dtype/scope/sha256/provenance
├── README.md
├── .gitignore                    # *.pt and data dirs are resource assets, not git
└── <dtype>/<scope>/<Op>/         # resource-stored golden tensors (gitignored)
    ├── case.pt                   # target-dtype quantized inputs + state
    ├── outputs.pt                # CPU FP64 compute, narrowed to target dtype
    ├── gradients.pt              # optional, narrowed gradients
    └── meta.json                 # source_sha256 / case_sha256 / reference provenance
```

`<dtype>` ∈ fp32/fp16/bf16, `<scope>` ∈ forward/forward_backward. Golden is
per (op, dtype, scope) because aligned golden quantizes inputs to the target dtype.

## Provenance

The canonical reference is **CPU FP64 on x86-64** (generated on the H200 host CPU,
torch 2.7.1+cu128). The GPU model is irrelevant to the golden — it is CPU-derived.
Cross-CPU-architecture variation (x86 vs ARM libm/SIMD) is ~1e-16 relative, far below
any grading threshold, so the same golden is valid across chips. manifest.json records
the reference CPU, torch version, and per-op source/case SHA-256.

## Storage

The `.pt` tensors are large (hundreds of MB to GB per operator); they are **resource
assets in shared storage**, not git-committed. Only `manifest.json` is tracked. The
skill mounts the data directory via `AI4S_GOLDEN_BASELINE` and the runner reuses it
with `--golden-baseline`, skipping CPU golden generation for operators present there.

## Reuse workflow

```
run_ai4s.py --golden-baseline <mounted accuracy_baseline> --dtype fp32 --with-backward ...
  -> for each op: if <baseline>/fp32/forward_backward/<Op>/meta.json exists, reuse it
  -> otherwise generate golden on CPU
  -> GPU validate + performance against the golden
  -> collect_cases.py
```

To extend the baseline to a new dtype/scope or new operators, generate the missing
golden once on the reference CPU and add it to the resource store + manifest.

The previous GraphTransformerConv golden used reversed attention endpoints.
Regenerate its golden from the updated operator before validation. The runner
checks the operator source hash before loading a saved golden.
