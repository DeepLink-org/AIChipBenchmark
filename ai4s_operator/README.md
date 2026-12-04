# AI4S 算子测试完整说明

> PyTorch GPU 性能阶段现默认 CUDA Graph，可用 `--execution-mode eager` 保留原计时。
> golden/validate 仍保持原流程，JAX 不受此开关影响。Graph 不支持时默认明确报错；
> 只有 `--graph-fallback eager` 才允许显式回退。批量性能及 all/performance 报告路径
> 新增执行模式层级，详见 [PyTorch 指南](pytorch/README.md) 的“性能执行方式”一节。

本文档说明 `ai4s_operator_tests_update` 的目录结构、算子接口、PyTorch/JAX 测试流程、精度评级、性能计时、结果文件、算子清单选择、多 GPU 运行方式和常见故障。

## 1. 项目用途

本仓库用于对 AI for Science（AI4S）算子进行统一的可执行性、数值精度和性能测试。当前包含 97 个算子源文件。

- 92 个 PyTorch 算子；
- 5 个 JAX 算子。

两套测试遵循同一条主线：

```text
加载算子
  → 生成对齐 golden（输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype）
  → 目标设备/目标 dtype 执行
  → 输出和梯度精度评级（配置驱动）
  → 性能预热与重复计时
  → JSON/CSV 汇总
```

测试使用算子文件中提供的初始化参数和输入生成逻辑，不需要 CMake、Make 或独立训练数据集。测试结果用于比较算子实现的可执行性、跨设备/精度一致性和执行开销，不等价于完整模型训练或真实业务数据集评估。

## 2. 目录结构

```text
ai4s_operator_tests_update/
├── README.md                         # 本完整说明（主入口）
├── 算子.md                           # 原始测试标准
├── accuracy_policy.json              # 默认评级策略（多等级 S/A/B/C/F，配置驱动；PyTorch/JAX 共用）
├── accuracy_policy_passfail.json     # 单容差 pass/fail 合格制示例
├── ACCURACY_POLICY.md                # 评级配置 schema 与加等级说明
├── operators/                        # 97 个算子源文件
├── pytorch/
│   ├── benchmark_operator.py         # PyTorch 单算子入口
│   ├── benchmark_batch.py            # PyTorch 批量入口
│   ├── discover_operators.py         # PyTorch 算子发现
│   ├── summarize_results.py          # 结果汇总
│   ├── accuracy_grading.py           # PyTorch 精度评级
│   ├── run_smoke_tests.sh            # PyTorch Smoke
│   ├── run_multi_gpu_batch.sh        # PyTorch 多 GPU 分片
│   ├── operator_files.txt            # PyTorch 算子清单，可作为 --operator-list 输入
│   ├── operator_manifest.json        # 发现结果及文件数量
│   └── test_*.py                     # 工具自检
└── jax/
    ├── benchmark_operator.py         # JAX 单算子入口
    ├── benchmark_batch.py            # JAX 批量入口
    ├── discover_operators.py         # JAX 算子发现
    ├── summarize_results.py          # 结果汇总
    ├── accuracy_grading.py           # JAX/NumPy 精度评级
    ├── operator_adapters.py          # 5 个 JAX 算子适配器
    ├── golden_io.py                  # NPZ golden 读写
    ├── run_smoke_tests.sh            # JAX Smoke
    ├── operator_files.txt            # 可作为 --operator-list 输入的清单
    ├── operator_manifest.json        # 发现结果及文件数量
    └── test_*.py                     # 工具自检
```

`test_*.py` 检查的是测试工具本身，不会自动加载全部 AI4S 算子。`test.sh` 是单独的个人测试脚本，不属于批量入口。

## 3. 算子文件接口

### PyTorch 算子

每个 PyTorch 文件需要提供：

```python
class Model(...):
    ...

def get_init_inputs():
    """返回 Model 初始化参数。"""

def get_inputs():
    """返回 Model 前向调用所需的输入。"""
```

测试入口会执行：

```python
model = module.Model(*module.get_init_inputs())
output = model(*module.get_inputs())
```

输入可以是 Tensor、list、tuple 或 dict 的嵌套结构。启用反向测试时，浮点/复数输入会建立梯度，参数梯度也会被收集。

### JAX 算子

JAX 文件通常提供 `Model`、`get_init_inputs()` 和 `get_inputs()`，但批量测试不会直接把模型对象闭包交给 JIT，而是通过 [operator_adapters.py](jax/operator_adapters.py) 将参数、浮点输入和整数图索引绑定成纯函数参数。

当前已适配的 JAX 算子为：

```text
GraphCastMeshMessagePassing_jax
MeshInteraction
Grid2MeshBipartite
Mesh2GridDecode
MeshMessagePassingEdgeNodeUpdate
```

如果新增 JAX 算子，除了在源文件中导入 JAX，还必须在 `operator_adapters.py` 中注册核心函数和输入结构，否则会在运行前报“没有适配器”。

## 4. 环境准备

### PyTorch

需要安装与目标 GPU 驱动匹配的 PyTorch。进入目录后检查：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)'
```

`GraphTransformerConv.py` 还需要 `torch-geometric`。脚本不会自动安装依赖、申请 GPU 或提交集群任务。

### JAX

需要安装 JAX、NumPy，以及与 NVIDIA GPU 匹配的 CUDA JAX 插件。检查：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/jax
python - <<'PY'
import jax
print("jax:", jax.__version__)
print("backend:", jax.default_backend())
print("devices:", jax.devices())
PY
```

如果只显示 CPU，`--device gpu` 会失败。NVIDIA CUDA 12 环境通常安装：

```bash
python -m pip install --upgrade "jax[cuda12]"
```

但 JAX 和 PyTorch 可能对 cuDNN 有不同版本要求。建议将两个框架放在不同虚拟环境中，避免升级 JAX CUDA 依赖覆盖 PyTorch 的 cuDNN。JAX 官方安装方式见其[安装文档](https://docs.jax.dev/en/latest/installation.html)。

### 选择物理 GPU

推荐使用：

```bash
CUDA_VISIBLE_DEVICES=7 ...
```

进程内的 GPU 7 会显示为逻辑设备 0，这是正常的。PyTorch 使用 `--device cuda`，JAX 使用 `--device gpu`；两个入口也接受显式的 `cuda:0`/`gpu:0` 形式。

## 5. 测试模式

单算子入口支持 `smoke`，两套入口的其余模式如下；批量入口不接受 `--mode smoke`，批量 Smoke 请使用各框架的 `run_smoke_tests.sh`。

| 模式 | 作用 | 是否需要 golden |
|---|---|---|
| `smoke` | 单算子初始化并执行一次前向，检查能否运行 | 否 |
| `golden` | 按被测 dtype 量化输入/权重，CPU FP64 计算后窄化输出，生成对齐基准 | 否 |
| `validate` | 在目标设备/dtype 上执行并进行精度评级 | 是 |
| `performance` | 使用 golden 输入执行预热和性能计时 | 是 |
| `all` | 依次执行 golden、validate、performance | 自动生成/复用 |

`smoke` 只说明一次执行成功，不能替代精度验证。`golden` 是精度参考，不是性能基准。

## 6. 单算子测试

### PyTorch

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_operator_tests_update/pytorch
```

以 `CFConv.py` 为例，先生成 fp32 对齐 golden（`--dtype` 须与后续 validate/performance 一致）：

```bash
python benchmark_operator.py \
  --file ../operators/CFConv.py \
  --mode golden \
  --device cpu --dtype fp32 \
  --with-backward \
  --output results/single/CFConv/golden
```

再做 GPU FP32 精度验证：

```bash
CUDA_VISIBLE_DEVICES=7 python benchmark_operator.py \
  --file ../operators/CFConv.py \
  --mode validate \
  --device cuda --dtype fp32 \
  --with-backward \
  --golden results/single/CFConv/golden \
  --accept-grade S \
  --output results/single/CFConv/accuracy.json
```

最后执行性能测试：

```bash
CUDA_VISIBLE_DEVICES=7 python benchmark_operator.py \
  --file ../operators/CFConv.py \
  --mode performance \
  --device cuda --dtype fp32 \
  --with-backward \
  --golden results/single/CFConv/golden \
  --warmup 20 --iterations 100 \
  --output results/single/CFConv/performance.json
```

单算子 `performance` 不读取 `accuracy.json`，因此不会自动执行精度门禁；它只要求 golden 有效。要让性能测试严格依赖精度等级，应使用批量入口。

### JAX

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/jax
```

下面以 `GraphCastMeshMessagePassing_jax.py` 为例：

```bash
CUDA_VISIBLE_DEVICES=7 python benchmark_operator.py \
  --file ../operators/GraphCastMeshMessagePassing_jax.py \
  --mode golden --device cpu --dtype fp64 \
  --profile canonical --with-backward \
  --output results/single/GraphCastMeshMessagePassing_jax/golden

CUDA_VISIBLE_DEVICES=7 python benchmark_operator.py \
  --file ../operators/GraphCastMeshMessagePassing_jax.py \
  --mode validate --device gpu --dtype fp32 \
  --profile canonical --with-backward \
  --golden results/single/GraphCastMeshMessagePassing_jax/golden \
  --accept-grade S \
  --output results/single/GraphCastMeshMessagePassing_jax/accuracy.json

CUDA_VISIBLE_DEVICES=7 python benchmark_operator.py \
  --file ../operators/GraphCastMeshMessagePassing_jax.py \
  --mode performance --device gpu --dtype fp32 \
  --profile canonical --with-backward \
  --golden results/single/GraphCastMeshMessagePassing_jax/golden \
  --warmup 20 --iterations 100 \
  --output results/single/GraphCastMeshMessagePassing_jax/performance.json
```

JAX 的 `performance` 阶段会先进行 JIT 编译，`compile_time_ms` 单独记录编译耗时，稳态执行时间不包含编译时间。

## 7. 批量测试

### 自动扫描全部算子

PyTorch：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch

CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --mode all --device cuda --dtype fp32 \
  --with-backward \
  --accept-grade S \
  --warmup 20 --iterations 100 \
  --output-dir results/batch_gpu7
```

JAX：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/jax

CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --mode all --device gpu --dtype fp32 --profile canonical \
  --with-backward \
  --accept-grade S \
  --warmup 20 --iterations 100 \
  --output-dir results/batch_gpu7
```

`--mode all` 对每个算子独立启动子进程。某个算子失败后会记录错误并继续测试其他算子。

### 不把精度等级作为性能门禁

如果想同时查看评级和性能，不要求评级达到某个等级，可以加：

```bash
--skip-accuracy-gate
```

例如 JAX：

```bash
CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --mode all --device gpu --dtype fp32 --profile canonical \
  --with-backward --skip-accuracy-gate \
  --warmup 20 --iterations 100 \
  --output-dir results/report_all_gpu7
```

PyTorch 使用相同参数。此时仍会保存 `accuracy_grade` 和 `passed`，但 C/F 或低于 `--accept-grade` 的算子也会尝试执行性能阶段。批量退出码仍可能因为精度阶段返回未达标而为 1，应以 summary 中的分阶段状态和性能 JSON 为准。

### 分阶段执行

分阶段适合把 CPU golden 和 GPU 测试放在不同环境：

```bash
# 1. 生成 golden（JAX：CPU FP64；PyTorch：对齐 golden，--dtype 须与目标 dtype 一致）
python benchmark_batch.py --mode golden --with-backward --output-dir results/batch

# 2. 目标设备精度验证
python benchmark_batch.py --mode validate --device gpu --dtype fp32 \
  --profile canonical --with-backward --accept-grade S --output-dir results/batch

# 3. 性能测试
python benchmark_batch.py --mode performance --device gpu --dtype fp32 \
  --profile canonical --with-backward --accept-grade S \
  --warmup 20 --iterations 100 --output-dir results/batch
```

PyTorch 命令只需将 `--device gpu` 改为 `--device cuda` 并进入 `pytorch/` 目录；PyTorch 的 golden 阶段也须显式传 `--dtype fp32`（与 validate/performance 一致），因为对齐 golden 按 dtype 独立生成、不跨 dtype 复用。三步必须保持算子目录、输出目录、seed、profile、前后向范围、设备和 dtype 一致。

## 8. 通过 TXT 选择算子

`--operator-list` 可用于 PyTorch 和 JAX 批量入口。TXT 每行写一个相对于 `--operator-dir` 的文件名：

```text
# 注释
CFConv.py
ChargePredictQEq
GraphTransformerConv.py
```

规则：

- 空行和以 `#` 开头的行会忽略；
- 可以省略 `.py` 后缀；
- 执行顺序与 TXT 顺序一致；
- 路径必须是相对于 `--operator-dir` 的文件名，不能写目录路径；
- PyTorch 清单中的文件必须是非 JAX 算子；
- JAX 清单中的文件必须是 JAX 算子；
- 重复项、缺失文件、错误后缀会直接报错；
- 实际执行的清单会复制到结果目录的 `operator_files.txt`。

Precious3 的模态投影测例按用途区分为两个文件：
`Precious3TextModalEmbeddingProjection.py`（1536 维文本模态）和
`Precious3KGModalEmbeddingProjection.py`（128 维 KG/基因模态）。
它们对应不同输入路径，不应按重复算子删除。

使用 PyTorch 现有清单：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch

CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --operator-dir ../operators \
  --operator-list operator_files.txt \
  --mode all --device cuda --dtype fp32 \
  --with-backward --skip-accuracy-gate \
  --output-dir results/list_batch_gpu7
```

使用 JAX 现有清单：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/jax

CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --operator-dir ../operators \
  --operator-list operator_files.txt \
  --mode all --device gpu --dtype fp32 --profile canonical \
  --with-backward --skip-accuracy-gate \
  --output-dir results/list_batch_gpu7
```

不指定 `--operator-list` 时，批量入口会直接扫描 `--operator-dir/*.py`。目录下的静态 `operator_files.txt` 不会被自动读取。

## 9. JAX profile

JAX 支持两种规模：

| profile | 用途 |
|---|---|
| `canonical` | 使用源文件定义的原始节点、边和特征规模，结果可用于正式性能记录 |
| `small` | 将节点、边、特征和隐藏维度缩小，用于环境、adapter、JIT 和流程检查 |

例如先做小规模测试：

```bash
CUDA_VISIBLE_DEVICES=7 python benchmark_batch.py \
  --mode all --device gpu --dtype fp32 --profile small \
  --with-backward --skip-accuracy-gate \
  --warmup 5 --iterations 10 --output-dir results/small_gpu7
```

`small` 与 `canonical` 的 golden 身份不同，不能交叉复用，也不能用 small 性能代表原始规模性能。`Grid2MeshBipartite` 等 GraphCast 图算子在 canonical 规模下可能需要很长的 CPU golden 生成、JIT 编译和反向传播时间，建议先用 `small` 检查流程。

## 10. 精度评级

评级完全由配置文件驱动：等级名称、每等级每 dtype 的 `(atol, rtol, fraction)` 三元组、达标比例门槛都在 policy 里定义，改标准/加等级不需要改代码。默认 [accuracy_policy.json](accuracy_policy.json) 为多等级分级制（S/A/B/C/F）；[accuracy_policy_passfail.json](accuracy_policy_passfail.json) 为单容差合格制（pass/fail、fraction 1.0）示例。配置 schema 与加等级方法见 [ACCURACY_POLICY.md](ACCURACY_POLICY.md)。两套框架都对每个输出 Tensor 单独比较，再取最差等级。

浮点元素的基本判定为：

```text
absolute_error = |actual - reference|
relative_error = absolute_error / max(|reference|, epsilon)
matched = absolute_error <= atol + rtol * |reference|
```

每个容差等级自带达标比例门槛（默认 99.9%），取第一个满足自身门槛的等级（best-first）。默认 S/A/B 阈值（atol, rtol）：

| dtype | S | A | B |
|---|---|---|---|
| FP32 | `(1e-8, 1e-6)` | `(1e-7, 1e-5)` | `(1e-6, 1e-4)` |
| FP16 | `(1e-5, 1e-3)` | `(1e-4, 2e-3)` | `(1e-3, 1e-2)` |
| BF16 | `(1e-5, 1.6e-2)` | `(1e-4, 3.2e-2)` | `(1e-3, 5e-2)` |
| FP64 | `(1e-16, 1e-14)` | `(1e-14, 1e-12)` | `(1e-12, 1e-9)` |

等级含义（默认 ladder，可在配置中增删/重命名）：

- `S`：最严格；`A`：次严格；`B`：基本接受；`C`：未达到 B；`F`：严重数值问题（异常非有限值、掩码不一致或意外全零坍塌）。
- 加一个等级只需在 `grades.order` / `grades.tolerance_grades` 与 `thresholds[dtype]` 增加一条 `{atol, rtol, fraction}` 配置；各等级 fraction 相互独立。
- `required_fraction` 可按 dtype（`required_fraction_by_dtype`）或前向/梯度侧别（`required_fraction_by_side`）覆盖，用于前向/梯度解耦门槛。

`--accept-grade` 只影响 `passed` 和批量性能门禁，不改变实际计算出的 `accuracy_grade`；缺省取配置 `grades.accept_grade`。例如一个实际为 A 的算子，在 `--accept-grade S` 下是 `passed=false`，在 `--accept-grade A` 下是 `passed=true`。

特殊处理包括：

- 整数/布尔输出严格相等比较，不先转 FP32；
- 合法全零和同位置同符号 Inf 不自动判 fatal；
- 目标低精度下的 FTZ 小量可按策略放宽指定等级（`ftz_apply_grades`，默认 A/B）；
- `--transcendental-factor 2/3` 放宽 `transcendental_relax_grades` 指定的等级（默认 A/B，S 不变）；
- 长归约算子可用 `operator_overrides[op].atol_scale` 登记归约调整系数（判据 `|err| <= atol*atol_scale + rtol*|ref|`）；
- 随机采样算子可返回 `needs_statistical_test`，不会伪装成普通数值评级；
- 启用 `--with-backward` 时，整体等级取前向和梯度等级中的较差者。

## 11. golden 基准与复用

### PyTorch（默认对齐口径）

golden 默认按被测 dtype 对齐生成：输入与权重先量化到被测 dtype，CPU 上转 FP64 计算参考，输出再窄化回被测 dtype。设备与参考同精度同输入，比较隔离实现误差（剔除输入量化与输出表示误差）。

```text
golden/<算子名>/
├── case.pt        # 被测 dtype 量化的输入、state_dict、公开 Tensor 属性
├── outputs.pt     # CPU FP64 计算后窄化回被测 dtype 的前向输出
├── gradients.pt   # 可选，同样窄化回被测 dtype 的输入/参数梯度
└── meta.json      # schema、seed、源码哈希、case_id、reference_dtype=float64、target_dtype、aligned 等
```

golden 按 dtype 独立（meta 带 `target_dtype`），**不跨 dtype 复用**：fp32/fp16/bf16 各自生成对齐 golden。fp32 时输入量化为恒等、输出窄化可忽略，与旧 FP64 参考等价。

### JAX

```text
golden/<算子名>/
├── case.npz
├── outputs.npz
├── gradients.npz  # 可选
└── meta.json
```

golden 复用前会检查：

- 源码 SHA256；
- schema 版本；
- CPU/FP64 参考设置；
- 目标 dtype（PyTorch `target_dtype`，须与本次被测 dtype 一致）；
- seed；
- profile（JAX）；
- 前向/反向范围；
- JAX adapter 版本；
- 数据文件校验和。

源码、seed、目标 dtype、profile 或前后向范围改变后，应生成新的 golden 或使用新的输出目录。golden 是精度基准，不能直接作为 `exec_eff` 的性能分母。

## 12. 性能指标

### PyTorch

- CUDA 使用 CUDA Event；CPU 使用 `perf_counter`；
- 输入复制、清梯度、状态重置和已知准备工作不计入计时；
- `kernel_time_us` 是执行片段的中位时间，不是 profiler 中所有 kernel 时间的简单相加；
- `peak_memory_mib` 是测量阶段的 CUDA 已分配显存峰值。

### JAX

- 使用 `jax.jit(...).lower(...).compile()`；
- `compile_time_ms` 单独记录 tracing/lowering/compile 墙钟时间；
- 每次测量调用等待输出 ready，避免异步提交时间被误当作执行时间；
- `metrics.kernel_time_us` 是同步后的执行中位时间；
- `allocator_peak_memory_mib` 是后端 allocator 报告的进程峰值，可能为 `null`；
- `memory_scope` 为 `process_allocator_peak_including_compilation`，通常包含编译阶段且不会重置。

常用性能字段：

```text
kernel_time_us
mean_time_us / latency_mean_us
p95_time_us / latency_p95_us
peak_memory_mib 或 allocator_peak_memory_mib
compile_time_ms（JAX）
exec_eff（提供 baseline 时）
```

性能结果受 GPU 型号、驱动、框架版本、进程并发和设备负载影响。跨机器比较时应保持相同的输入 case、dtype、前后向范围和计时口径。

## 13. 结果目录和报告

PyTorch 示例：

```text
results/batch_gpu7/forward_backward/
├── operator_files.txt
├── golden/<算子名>/
├── accuracy/cuda/fp32/<算子名>.json
├── perf/cuda/fp32/<算子名>.json
├── logs/
└── reports/cuda/fp32/
    ├── all.summary.json
    ├── all.report.json
    └── all.report.csv
```

JAX 示例：

```text
results/batch_gpu7/canonical/forward_backward/
├── operator_files.txt
├── golden/<算子名>/
├── accuracy/gpu/fp32/<算子名>.json
├── perf/gpu/fp32/<算子名>.json
├── logs/
└── reports/gpu/fp32/
    ├── all.summary.json
    ├── all.report.json
    └── all.report.csv
```

建议按以下顺序查看：

1. `all.summary.json`：查看每个阶段的成功、错误、跳过和未达标状态；
2. `all.report.csv`：查看可汇总的精度和性能指标；
3. 单算子 accuracy JSON：查看每个输出、每个梯度的详细误差；
4. logs：查看导入、JIT、显存或运行错误。

`summary` 的 `operator_count` 是本轮选中的算子数，`stage_status_counts` 是阶段记录数，不是去重后的算子数。

## 14. 状态和退出码

批量 summary 常见状态：

| 状态 | 含义 |
|---|---|
| `success` | 当前阶段成功 |
| `reused` | 复用了兼容 golden |
| `below_accept_grade` | 已完成精度计算，但未达到验收门槛 |
| `error` | 导入、依赖、设备、内存或执行错误 |
| `skipped_no_valid_golden` | 没有可复用的 golden |
| `skipped_accuracy_gate` | 精度缺失、不匹配或未达到门槛 |
| `needs_statistical_test` | 需要分布/统计检验 |
| `not_evaluated` | 没有可评级输出 |

单算子通常使用：

```text
0：成功/达到验收门槛
1：运行或配置错误
2：执行完成但未达到 accept-grade
3：未评级或需要统计检验
```

批量测试会继续处理其他算子；只要 summary 中存在错误、未达标或跳过项，批量命令通常返回 1。使用 `--skip-accuracy-gate` 时，性能阶段可以继续执行，但精度阶段的状态仍会保留。

## 15. PyTorch 多 GPU 并行

`pytorch/run_multi_gpu_batch.sh` 会把非 JAX 算子轮询分片，每个 GPU 启动一个独立的批量进程。它是不同算子之间的任务并行，不会把同一个算子拆到多张 GPU 上。

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch

bash run_multi_gpu_batch.sh \
  ../operators results/batch_8gpu fp32 B 0,1,2,3,4,5,6,7
```

参数顺序：

```text
1. OPERATOR_DIR
2. OUTPUT_DIR
3. DTYPE
4. ACCEPT_GRADE
5. GPU_IDS（逗号分隔）
```

环境变量：

```bash
WITH_BACKWARD=0 bash run_multi_gpu_batch.sh ...
SKIP_ACCURACY_GATE=1 bash run_multi_gpu_batch.sh ...
```

每张卡会生成独立的 `gpu_<id>/` 结果和日志，根目录生成 `multi_gpu.summary.json`、`multi_gpu.report.json` 和 `multi_gpu.report.csv`。脚本会先串行生成 CPU FP64 golden，再并行执行 GPU validate/performance，以减少主机内存竞争。

如果已经用普通批量入口生成了共享的 CPU FP64 golden，可以跳过多卡脚本中的 golden 阶段，直接复用已有目录：

```bash
# 例如 golden 目录为 results/batch_fp64_fp32/forward_backward/golden
SKIP_GOLDEN=1 \
GOLDEN_DIR="$(pwd)/results/batch_fp64_fp32/forward_backward/golden" \
SKIP_ACCURACY_GATE=1 WITH_BACKWARD=1 \
bash run_multi_gpu_batch.sh \
  ../operators results/batch_multi_gpu_fp32 fp32 B 0,1,2,3,4,5,6,7
```

`GOLDEN_DIR` 必须直接包含每个算子目录，例如 `GOLDEN_DIR/CFConv/meta.json`。共享 golden 的 `seed`、前后向范围和源码版本必须与多卡测试一致；脚本会由每个 worker 重新校验兼容性。

## 16. 工具自检和预览

当前仓库不要求安装 pytest；可以用 Python 标准库执行工具测试：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op

PYTHONPATH=ai4s_operator_tests_update/pytorch \
python -m unittest discover \
  -s ai4s_operator_tests_update/pytorch -p 'test_*.py' -v

PYTHONPATH=ai4s_operator_tests_update/jax \
python -m unittest discover \
  -s ai4s_operator_tests_update/jax -p 'test_*.py' -v
```

语法检查：

```bash
python -m py_compile ai4s_operator_tests_update/pytorch/*.py
python -m py_compile ai4s_operator_tests_update/jax/*.py
bash -n ai4s_operator_tests_update/pytorch/run_multi_gpu_batch.sh
```

只预览 PyTorch 批量命令：

```bash
cd ai4s_operator_tests_update/pytorch
python benchmark_batch.py --mode all --device cuda --dtype fp32 \
  --operator-list operator_files.txt --output-dir /tmp/ai4s_dryrun --dry-run
```

JAX 使用同样的参数，只需将入口改为 `jax/benchmark_batch.py` 并将设备改为 `gpu`。

## 17. 常见问题

### JAX 报 `Unknown backend: 'gpu'`

当前 Python 环境只有 CPU 版 `jaxlib`，或 CUDA plugin 没有被当前解释器找到。检查 `jax.devices()` 和 `jax.default_backend()`，确认 CUDA 版 JAX 与驱动匹配。

### `pip check` 报 PyTorch 与 cuDNN 冲突

这表示 Python 包元数据要求的 cuDNN 版本与实际安装版本不一致。即使简单卷积可以运行，某些算子仍可能在运行时失败。建议用独立虚拟环境隔离 PyTorch 与 JAX；不要在未验证的情况下反复覆盖共享环境中的 cuDNN。

### GraphCast 图算子很慢

`Grid2MeshBipartite` 等算子使用百万级节点/边和 512 维特征，canonical 规模包含巨型边 MLP、scatter/segment reduction、JIT 编译和反向传播。先使用：

```bash
--profile small --warmup 5 --iterations 10
```

确认流程后，再运行 canonical。可用 `watch -n 1 nvidia-smi` 观察显存和 GPU 利用率。

### 性能阶段被跳过

检查：

- golden 是否存在且与当前源码、seed、profile、前后向范围匹配；
- accuracy JSON 的 dtype/device/case_id/policy 是否匹配；
- `accuracy_grade` 是否达到 `--accept-grade`；
- 若只想查看性能，批量模式加 `--skip-accuracy-gate`，或直接使用单算子 `--mode performance`。

### 结果能否跨 profile、dtype 或框架复用

不能。JAX `small` 与 `canonical`、PyTorch 与 JAX 的 golden 格式、不同 dtype 和不同前后向范围都具有不同 case 身份，必须分别生成和验证。

## 18. 当前限制

- 随机采样算子尚未自动完成专用统计分布检验；
- FP8/FP4 专用量化路径、独立 IEEE 754 硬件探测和真实科学数据集评估不在当前入口内；
- JAX 多 GPU 分片调度未实现，当前 JAX 批量入口是单进程/单设备；
- 性能 `exec_eff` 只有在提供同配置的参考芯片性能 JSON 时才计算；
- 测试结果受依赖版本、GPU 驱动、设备负载和并发情况影响，应保留结果中的环境字段。

## 19. 相关文件

- [PyTorch 使用指南](pytorch/README.md)
- [JAX 使用指南](jax/README.md)
- [算子源文件说明](operators/README.md)
- [精度策略](accuracy_policy.json)
- [原始测试标准](算子.md)
