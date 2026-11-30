# JAX AI4S 算子测试

主入口是 `benchmark_batch.py`，完整流程为 **CPU FP64 golden → 目标设备精度分级 → 达到门槛后测性能 → 汇总 JSON/CSV**。默认扫描上一级 `operators/` 目录中真正导入 JAX 的 5 个文件，也可以通过 `--operator-list` 指定 TXT 清单：

| 算子 | 参数和输入适配 |
|---|---|
| `GraphCastMeshMessagePassing_jax` | 参数字典；节点、边特征和图索引 |
| `MeshInteraction` | 参数字典；节点、边特征和图索引 |
| `Grid2MeshBipartite` | 参数字典；网格、网面、边特征和图索引 |
| `Mesh2GridDecode` | 参数字典；网面、网格、边特征和图索引 |
| `MeshMessagePassingEdgeNodeUpdate` | 从模型属性提取 12 个参数数组和图索引 |

[operator_adapters.py](operator_adapters.py) 将权重、浮点输入和整数图索引显式作为纯函数参数，调用源文件的计算核心。JIT 执行与自动微分不依赖隐藏在模型绑定方法中的权重。新增其他接口的 JAX 算子时，需要先补充适配器；仅被扫描到并不代表已适配。

源算子不复制、不改写。工具不依赖 PyTorch，两套工具共享上一级的 [accuracy_policy.json](../accuracy_policy.json)，依据 [算子.md](../算子.md) 分级。路径和命名说明见[总 README](../README.md)。

## 1. 准备环境与选择规模

在已安装 JAX、NumPy 及目标设备后端的环境中执行。框架与 CUDA/驱动匹配方法见 [JAX 官方安装说明](https://docs.jax.dev/en/latest/installation.html)。脚本不会自动安装依赖或分配集群资源。

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/jax
python -c 'import jax, numpy; print("JAX:", jax.__version__); print("Devices:", jax.devices())'
```

`--device cpu` 使用 CPU，`gpu` 使用首个可见 GPU，`gpu:1` 使用第 2 个可见 GPU；`cuda`/`cuda:1` 也接受并归一化为 `gpu`/`gpu:1`。当前 CLI 未提供 TPU 选择。请求的后端不可用时记录错误，不静默换设备。

| 设置 | 含义 |
|---|---|
| `--dtype fp32/fp16/bf16/fp64` | 目标浮点 dtype；golden 始终是 CPU FP64 |
| `--with-backward` | 同时保存/校验输入和参数梯度，并计时前向＋反向 |
| `--accept-grade S/A/B` | 精度验收门槛；默认 B，本文示例显式选择 S |
| `--operator-list` | TXT 算子清单；每行一个相对于 `--operator-dir` 的文件名，保留清单顺序 |
| `--skip-accuracy-gate` | 保留精度评级，但不按等级阻止性能测试 |
| `--profile canonical` | 默认值；使用源算子的原始输入规模 |
| `--profile small` | 缩小图规模，检查环境与测试流程 |

原始模型含约 104 万网格节点、最高约 311 万条边及 512 维特征，CPU FP64 基准也需要较大内存。`small` 将潜在/隐藏维度设为 16，网面节点 64、网格节点 128、边数 256、batch 1，仅修改动态导入模块中已有的规模常量。**小规模结果不能代表原始规模性能。** 两种规模的结果目录和基准身份分别记录，禁止交叉复用。

## 2. 可选：先检查一次前向

```bash
# 位置参数：[算子目录] [设备] [dtype] [profile]
bash run_smoke_tests.sh \
    ../operators gpu fp32 small
```

全部省略时默认 `../operators/` 目录、`gpu`、`fp32`、`small`。Smoke 结果写入 `results/smoke/small/gpu/fp32/`，日志位于 `results/logs/smoke/small/gpu/fp32/`。

Smoke 会 JIT 编译并执行一次前向，记录形状和编译阶段耗时；不生成 golden/梯度、不分级、不做重复性能测量。其成功不等于精度通过。批量 `--mode all` 不会自动运行或读取 Smoke 来筛选算子。

## 3. 批量完整测试

先预览计划，不运行算子、不写测试结果：

```bash
python benchmark_batch.py --mode all --device gpu --dtype fp32 --profile canonical \
    --with-backward --accept-grade S --output-dir results/batch --dry-run
```

实际运行：

```bash
python benchmark_batch.py --mode all --device gpu --dtype fp32 --profile canonical \
    --with-backward --accept-grade S --warmup 20 --iterations 100 \
    --output-dir results/batch
```

脚本逐个算子执行 golden、validate、performance，每个阶段使用独立进程。精度达到 S 才进入性能阶段；单个算子报错继续处理其他算子。`--timeout 1800` 可为每个算子每阶段设置 1800 秒超时，默认不设超时。

通过 TXT 指定算子时，清单支持空行、以 `#` 开头的注释和省略 `.py` 后缀。例如 `selected_jax.txt`：

```text
# 本轮只测两个算子
MeshInteraction
Grid2MeshBipartite.py
```

执行指定清单：

```bash
python benchmark_batch.py --mode all \
    --operator-dir ../operators --operator-list selected_jax.txt \
    --device gpu --dtype fp32 --profile canonical \
    --with-backward --skip-accuracy-gate \
    --warmup 20 --iterations 100 --output-dir results/selected_batch
```

清单中的重复项、文件不存在、非 `.py` 文件或非 JAX 算子会直接报错。本轮实际使用的文件名会写入结果目录中的 `operator_files.txt`。

如果只想记录评级和性能，不将评级作为性能门槛，添加 `--skip-accuracy-gate`：

```bash
python benchmark_batch.py --mode all --device gpu --dtype fp32 --profile canonical \
    --with-backward --skip-accuracy-gate --warmup 20 --iterations 100 \
    --output-dir results/batch
```

此时 validate 仍会生成 S/A/B/C/F 评级及 `passed` 字段；即使评级低于 `--accept-grade`、未评级或精度阶段报错，只要 golden 有效，脚本仍会尝试 performance。批量最终退出码仍会反映精度阶段失败，应从 summary 和性能结果判断各阶段是否完成。

若先试小规模，统一将 `--profile canonical` 改为 `--profile small`。只测前向则在全部阶段去掉 `--with-backward`，此时不保存梯度，性能只测前向。

### 分阶段执行的等价命令

分开执行适合先在 CPU 环境生成基准，再到 GPU 环境验证。三个阶段须保持 `--operator-dir`、`--output-dir`、`--profile`、`--seed` 和是否带 `--with-backward` 一致；验证与性能还需保持目标设备、dtype 和分级配置一致。

```bash
# 第一步：批量生成 CPU FP64 基准和梯度
python benchmark_batch.py --mode golden --profile canonical \
    --with-backward --output-dir results/batch

# 第二步：GPU FP32 前向和梯度精度分级
python benchmark_batch.py --mode validate --device gpu --dtype fp32 --profile canonical \
    --with-backward --accept-grade S --output-dir results/batch

# 第三步：仅对符合上述精度门槛的算子测前向＋反向性能
python benchmark_batch.py --mode performance --device gpu --dtype fp32 --profile canonical \
    --with-backward --accept-grade S --warmup 20 --iterations 100 \
    --output-dir results/batch
```

golden 自动使用 CPU FP64，忽略目标 GPU/dtype 设置。performance 不重新验证精度，只核对已有验证记录与当前基准、设备、dtype、前后向范围、profile、策略内容和适配器版本是否一致，并检查等级。

第三步添加 `--skip-accuracy-gate` 后，performance 不要求已有精度结果或等级达标，但仍要求兼容且完整的 golden：

```bash
python benchmark_batch.py --mode performance --device gpu --dtype fp32 --profile canonical \
    --with-backward --skip-accuracy-gate --warmup 20 --iterations 100 \
    --output-dir results/batch
```

## 4. 单算子的三步命令

以下以 `MeshInteraction` 的原始规模、含梯度测试为例。单算子 `--output` 在 golden 模式是目录，其他模式是 JSON 文件路径。

```bash
python benchmark_operator.py \
    --file ../operators/MeshInteraction.py \
    --mode golden --device cpu --dtype fp64 --profile canonical --with-backward \
    --output results/single/canonical/MeshInteraction/golden

python benchmark_operator.py \
    --file ../operators/MeshInteraction.py \
    --mode validate --device gpu --dtype fp32 --profile canonical --with-backward \
    --golden results/single/canonical/MeshInteraction/golden --accept-grade S \
    --output results/single/canonical/MeshInteraction/accuracy.json

python benchmark_operator.py \
    --file ../operators/MeshInteraction.py \
    --mode performance --device gpu --dtype fp32 --profile canonical --with-backward \
    --golden results/single/canonical/MeshInteraction/golden --warmup 20 --iterations 100 \
    --output results/single/canonical/MeshInteraction/perf.json
```

**单算子 performance 直接测性能，不读取 accuracy.json 的验收门槛。** 请先确认 validate 达标；需要自动门禁时使用批量入口。

## 5. 基准、梯度与结果文件

```text
results/batch/canonical/forward_backward/
├── operator_files.txt
├── golden/<算子名>/
│   ├── case.npz                   # params、values、indices、static，前向前的数据
│   ├── outputs.npz                # CPU FP64 前向输出
│   ├── gradients.npz              # CPU FP64 parameters / inputs 梯度
│   └── meta.json                  # 基准身份、文件校验值、环境及配置
├── accuracy/gpu/fp32/<算子名>.json
├── perf/gpu/fp32/<算子名>.json
├── logs/
│   ├── golden/<算子名>.log
│   ├── accuracy/gpu/fp32/<算子名>.log
│   └── perf/gpu/fp32/<算子名>.log
└── reports/gpu/fp32/
    ├── all.summary.json           # 成功、失败、未达标、跳过情况
    ├── all.report.json            # 合并后的详细结果
    └── all.report.csv             # 表格摘要
```

只测前向时目录为 `forward/`；小规模为 `small/`；分阶段运行的报告文件前缀分别为 `golden`、`validate`、`performance`。没有可汇总验证/性能记录时只产生 summary。先看 summary，再看报告与日志；不能仅按 CSV 行数推算覆盖率。

`gradients.npz` 仅在 golden 带 `--with-backward` 时生成。`parameters` 保存参数字典梯度，`inputs` 是与浮点 `values` 对应的梯度元组。整数图索引不求导。验证阶段计算目标设备梯度并将误差写入 JSON，不额外保存目标梯度数组。

梯度用 `jax.vjp`，对所有输出传入全 1 的上游梯度，相当于对输出元素总和求参数/输入梯度；不含优化器更新。未影响输出的浮点参数/输入由 JAX 返回零梯度。这是一次 VJP 校验，不是完整 Jacobian 或有限差分检查。[JAX VJP 文档](https://docs.jax.dev/en/latest/_autosummary/jax.vjp.html)

NPZ 保存数组及 JSON 树结构，读取禁用 pickle。查看已生成基准的方式：

```bash
python - <<'PY'
from golden_io import load_tree
from accuracy_grading import tensor_leaves
value = load_tree('results/batch/canonical/forward_backward/golden/MeshInteraction/gradients.npz')
for name, array in tensor_leaves(value, 'gradients').items():
    print(name, array.shape, array.dtype)
PY
```

文件包含模型权重、浮点输入和索引，验证/性能读取同一份值再转成目标 dtype。每个基准附带源代码、数据文件 SHA256、profile、seed、适配版本和前后向范围，配置或校验不符时拒绝复用。此 NPZ 基准不能与 PyTorch 的 `.pt` 基准互用。

## 6. 精度与分级方法

启用 `jax_enable_x64=True`，显式用 CPU 上的 FP64 输入/参数生成参考，并检查浮点输出和梯度没有降回低精度。JAX 默认禁用 FP64，因此必须打开此配置。[JAX dtype 说明](https://docs.jax.dev/en/latest/101/arrays.html)

源函数中未指定 dtype 的初始化在 x64 模式下采用其默认精度；显式 FP32 初始化保留其生成值，再转换成 FP64。转换不会恢复已丢失的初始化精度。`--seed` 控制模型初始化；当前源码 `get_inputs()` 内固定使用 seed 42。生成 golden 后直接重放保存值，不重新随机生成。

参考与目标均调用源文件同一计算核心，经 JIT 执行；这是跨设备/精度一致性检查，不能替代独立数学实现验证。源码内部如存在硬编码低精度中间量，仍需要逐算子审计。当前 5 个算子使用随机合成图输入，不代表真实科学数据集上的模型评估。

NumPy 在 CPU FP64/complex128 上比较结果，每个输出/梯度张量分别评级：

```text
absolute_error[i] = |test[i] - ref[i]|
relative_error[i] = absolute_error[i] / max(|ref[i]|, epsilon)
matched[i] = absolute_error[i] <= Atol + Rtol * |ref[i]|
```

从 S、A、B 依次检查，至少 **99.9% 有限元素**达标才获得该级；多个张量取最差等级，有反向时整体取前向和梯度中较差的等级。1000 个元素允许 1 个离群点，999 个元素不允许 1 个。验收门槛只控制是否通过，不改变实际等级。

每格为 `(Atol, Rtol)`，实际以共享策略文件为准：

| dtype | S | A | B |
|---|---|---|---|
| FP32 | `(1e-8, 1e-6)` | `(1e-7, 1e-5)` | `(1e-6, 1e-4)` |
| FP16 | `(1e-5, 1e-3)` | `(1e-4, 2e-3)` | `(1e-3, 1e-2)` |
| BF16 | `(1e-5, 1.6e-2)` | `(1e-4, 3.2e-2)` | `(1e-3, 5e-2)` |
| FP64 | `(1e-16, 1e-14)` | `(1e-14, 1e-12)` | `(1e-12, 1e-9)` |

- 有限结果未达到 B 为 C；原文 FP64 B/C 之间的空档以此规则补齐。
- 任意非预期 NaN/Inf、无穷掩码不匹配或未达 B 的意外全零坍塌为 F；原文“大量”未量化，脚本采用上述明确口径。
- 合法全零不判 F；同位置同符号 Inf 排除在有限误差统计之外。CPU 参考含 NaN 则报错，全部为空/仅匹配 Inf 时不评级。
- 整数/布尔输出严格相等为 S，否则 C；不转浮点比较整数。
- FTZ：目标为零、参考非零且小于目标 dtype 最小正规数、绝对误差 `<1e-7` 时允许 A/B 通过；S 仍按正常容差。
- `--transcendental-factor 2/3` 可显式放宽 A/B 的绝对和相对阈值，S 不变；默认 1，不自动放宽整个融合算子。
- 相对误差 epsilon 为 FP32/FP16/BF16 的 `1e-30`，FP64 的 `1e-300`。
- `max_atol/max_rtol` 是前向各浮点输出最大误差，均值按有限元素数加权；余弦取各非零向量最小值，零向量为 `null`，不参与分级。
- `forward_accuracy`、`gradient_accuracy` 分别保留详细误差、每张量等级和 S/A/B 达标比例；顶层 `accuracy_grade` 是整体等级，顶层 `metrics` 的误差值仅描述前向。

## 7. 性能计算、编译和执行效率

脚本用 `jax.jit(step).lower(...).compile()` 编译完整前向或前向＋VJP；先完成输入传输和编译，再执行一次初始化调用、预热和重复测量。每次调用都等待所有输出/梯度数组就绪，防止将异步提交耗时当作实际计算耗时。编译阶段单列，不计入稳态执行延迟。[JAX 编译说明](https://docs.jax.dev/en/latest/aot.html)、[JAX 性能测量说明](https://docs.jax.dev/en/latest/201/profiling.html)

无需手动执行 CMake/Make，但 JAX 会在运行时编译，新的 shape/dtype/设备或独立进程可能再次编译；有编译缓存时报告的是本次实际编译/缓存加载阶段耗时。

| 字段 | 含义 |
|---|---|
| `framework` | `jax` |
| `op` | 算子名，不带 `.py`；另保留 `operator` 兼容字段 |
| `dtype` | `float32`、`float16`、`bfloat16` 或 `float64` |
| `profile` | `canonical` 或 `small` |
| `compile_time_ms` | 本次 tracing/lowering/compile 阶段墙钟耗时，毫秒 |
| `metrics.kernel_time_us` | 同步后的单次执行墙钟时间中位数，微秒 |
| `latency_mean_us` / `latency_p95_us` | 平均值 / NumPy 线性插值 P95，微秒 |
| `timing_method` | `jax_blocking_wall`，包含主机提交和等待开销 |
| `timing_scope` | `forward` 或 `forward_backward` |
| `allocator_peak_memory_mib` | 后端可提供时的进程分配器峰值；否则 `null` |
| `memory_scope` | `process_allocator_peak_including_compilation`，包括编译阶段，未重置峰值 |
| `exec_eff` | 参考芯片时间 / 目标芯片时间 × 100%；默认 `null` |

`kernel_time_us` 沿用标准字段名，这里并非 profiler 的纯 GPU kernel 时间。不能直接用 PyTorch CUDA Event 时间与此同步墙钟时间相除。`jax_default_matmul_precision="highest"` 固定矩阵乘法精度设置；这不保证不同后端实现完全相同。

批量入口未提供性能参考目录，因此 `exec_eff` 为 `null`。单算子 performance 可以加 `--baseline-result /参考芯片的同配置性能.json`；脚本核对同一框架、算子、dtype、基准身份、profile、前后向范围和计时方法。CPU FP64 golden 是精度参考，不作为效率分母。效率比较需自行控制框架版本、设备负载和运行环境。

## 8. 错误、退出码与工具检查

summary 常见状态：`success` 成功，`reused` 复用兼容基准，`below_accept_grade` 未达验收级别，`error` 运行错误，`skipped_no_valid_golden` 缺少兼容基准，`skipped_accuracy_gate` 精度记录缺失/不匹配/未达标。`stage_status_counts` 统计阶段记录数，不是去重算子数。

单算子退出码为 `0` 成功/达标，`1` 错误，`2` 未达门槛，`3` 未评级。批量会继续其他算子，结束时只要有错误、未达标或跳过就返回 `1`；这不表示整批未执行。

```bash
# 重新生成文件名清单，不导入/运行源算子
python discover_operators.py

# 合成数据检查，不加载真实 AI4S 算子
python -m unittest discover -p 'test_*.py' -v
```

当前开发解释器没有 JAX，已进行不依赖框架的评分、基准文件和调度检查；JAX 运行时/JIT/VJP 和真实算子测试仍需在你的 JAX 环境执行。FP8/FP4、独立 IEEE 754 硬件探测、真实科学数据集指标、多机调度均不在当前脚本实现范围内。
