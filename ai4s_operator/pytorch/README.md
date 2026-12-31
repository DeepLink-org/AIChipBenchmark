# PyTorch AI4S 算子测试使用指南

## 性能执行方式：默认 CUDA Graph

从 `ai4s_operator/pytorch/` 运行。下面只跑一轮性能，覆盖 [固定 K 表](fixed_graph_repeats.json)中的 266 个 FP32 前向＋反向测例。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark_batch.py \
  --mode performance --device cuda --dtype fp32 --with-backward \
  --skip-accuracy-gate \
  --output-dir "results/perf_$(date +%Y%m%d_%H%M%S)"
```

只测 FP32 前向时，省略 `--with-backward`，自动读取[前向固定 K 表](fixed_graph_repeats_forward.json)。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark_batch.py \
  --mode performance --device cuda --dtype fp32 \
  --skip-accuracy-gate \
  --output-dir "results/forward_$(date +%Y%m%d_%H%M%S)"
```

每个测例在各 GPU 上使用相同的 K，先预热 20 次图重放，再用 CUDA Event 计时 100 次。每个样本取整图耗时除以 K。命令用 seed 42 重建输入和初始模型状态，并校验它们与标定测例一致。已有对应的 golden 时，也可以通过 `--golden-dir` 提供。

需要限定算子时，加 `--operator-list <清单文件>`，每行一个算子文件名。图准备阶段检查捕获和重放能否执行，失败记为 `unsupported_cuda_graph`；计算精度由 Golden 分级测试判断。表外测例会明确提示缺少固定 K。测其他精度时，可以选择 `--execution-mode eager` 并提供对应的 golden。

单算子用法：

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark_operator.py \
  --file ../operators/CFConv.py --mode performance --device cuda --dtype fp32 \
  --with-backward --output results/CFConv.performance.json
```

上述命令的批量结果：

```text
<output-dir>/forward_backward/perf/cuda/fp32/cuda_graph/<算子名>.json
<output-dir>/forward_backward/reports/cuda/fp32/cuda_graph/performance.report.csv
<output-dir>/forward_backward/reports/cuda/fp32/cuda_graph/performance.summary.json
```

使用 Eager 时，路径中的执行模式层为 `eager`。只测前向时，`forward_backward` 改为 `forward`。下文出现的旧性能路径需补上执行模式这一层。

在 CSV 中查看 `mean_time_us` 和实际 K（`graph_repeats`）。K&gt;1 时均值和 P95 都基于组平均样本。单算子 JSON 保存归一化样本、整图样本与实际预热时长。`metrics.cv_pct` 描述单轮样本的波动。跨轮比较时，用相同配置的各轮 `mean_time_us` 另算样本 CV。

多卡脚本默认用 CUDA Graph，可通过 `EXECUTION_MODE=eager` 切换执行方式。

原目录中的 PyTorch 脚本已移至本目录；现在从 `pytorch/` 执行下列命令。分级配置与 JAX 工具共用上一级的 `accuracy_policy.json`。文件命名迁移及全部路径参数见[总 README](../README.md)。

**批量精度和性能测试的主入口是 `benchmark_batch.py`。** 它默认自动查找非 JAX 算子，也可以通过 `--operator-list` 指定 TXT 清单，依次完成 **对齐 golden 生成（按 dtype 量化输入/权重 + CPU FP64 计算 + 输出窄化）→ 目标设备精度分级 → 达到验收等级后测性能 → 汇总结果**。

默认算子目录为统一的 [算子源码目录](../operators)，目前有 **92 个非 JAX 算子**，执行时会重新扫描。测试使用各文件提供的 `Model`、`get_init_inputs()`、`get_inputs()`，采用文件自带的原始输入规模和 PyTorch Eager，不需要先执行 CMake/Make。

分级依据：[算子.md](../算子.md)。本文主要流程示例包含 **前向、梯度精度校验，以及前向＋反向性能测试**；只测前向的用法见第 5 节。文档中的命令需要由使用者执行，示例数据不是实测结果。

首次运行按第 1～4 节操作；修改参数和重跑见第 5 节；精度、性能计算细则放在第 7～8 节。

## 完整流程图

```mermaid
flowchart TD
    A[准备 Python、PyTorch 和目标设备环境] --> B[自动扫描非 JAX 算子]
    B --> C[为当前算子生成或复用当前 dtype 的对齐 golden]
    C --> D{基准是否有效}
    D -->|否| E[记录失败或跳过原因]
    D -->|是| F[目标设备精度分级：配置等级 ladder，默认 S/A/B/C/F]
    F --> G{是否达到 accept-grade}
    G -->|否或未评级| E
    G -->|是| H[预热并重复执行性能测试]
    H --> I[记录性能结果或运行错误]
    E --> J{还有未处理的算子}
    I --> J
    J -->|是| C
    J -->|否| K[遍历完成后生成 summary、JSON 和 CSV]
```

`--mode all` 按“一个算子的 golden → validate → performance”逐个执行，每个阶段使用独立子进程。单个算子失败不会中断其他算子。

**Smoke 是可选的提前检查，`--mode all` 不会自动运行 Smoke，也不会读取 Smoke 结果作为后续筛选条件。** Smoke 成功只能说明一次前向能执行，不能代替精度或性能测试。

## 1. 准备环境

先进入测试脚本目录，并使用已安装目标设备适配版 PyTorch 的 Python 环境：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch

# 查看当前 Python 的 PyTorch 及 CUDA 是否可用
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.cuda.is_available())'
```

当前支持 CPU、CUDA，以及使用 PyTorch CUDA 接口的兼容设备。脚本不会安装依赖或申请 Slurm 资源，应在已获得资源的环境中运行。

先确定本轮的三个设置：

| 设置 | 本文示例 | 含义 |
|---|---|---|
| 待测设备/精度 | `--device cuda --dtype fp32` | 在 GPU 上测试 FP32；CPU 参考按被测 dtype 对齐（FP64 计算后窄化回该 dtype） |
| 测试范围 | `--with-backward` | 生成梯度、校验梯度，性能测前向＋反向 |
| 验收门槛 | `--accept-grade S` | 只有 S 级进入性能阶段；可按项目要求改成 A 或 B |

脚本默认门槛是 B；本文明确指定 S，作为高精度 AI4S 测试示例。门槛只控制是否验收及是否测性能，不会改变计算出的精度等级。

### 自适应精度比较

使用 `--accuracy-repeat 100 --accuracy-probe 10` 时，每次精度比较后检查最近连续 10 次综合等级。若等级完全一致，即以该等级结束精度比较。否则继续采样，最多比较 100 次。达到上限仍未稳定时，取全部历史样本的中位综合等级。若该等级的一致率低于策略阈值（默认 60%），保留中位等级及其对应的实际观测结果，同时标记 `undetermined=true`。前向、反向及综合等级分布仍统计全部已比较的样本。

独立精度测试停止比较时同时停止计算。JSON 中的 `accuracy_repeat`、`accuracy_executed` 和 `timing.iterations` 记录实际比较及执行次数。合并精度与性能计时的 Eager 流程保留所需的完整计时样本。独立性能测试仍按原有预热、K 值和采样次数执行。

## 2. 首次测试：一条命令完成全部阶段

在上述目录执行：

```bash
python benchmark_batch.py --mode all \
    --device cuda --dtype fp32 \
    --with-backward --accept-grade S \
    --warmup 20 --iterations 100 \
    --output-dir results/batch
```

这条命令会：

1. 扫描全部非 JAX `.py` 文件，保存文件清单。
2. 对每个算子生成或复用当前 dtype 的对齐基准，保存量化输入、初始模型状态、窄化前向输出及梯度。
3. 在目标设备上加载同一份输入和模型状态，对前向输出、输入梯度和参数梯度分别评级。
4. 整体精度达到 S 的算子进入性能测试，预热 20 次，再测量 100 次。
5. 记录各阶段成功、失败和跳过原因，自动汇总 JSON/CSV。

**使用这条命令后，不需要再手工执行第 3 节的三个阶段。** 第 3 节是分开操作的另一种方式。

只想预览将执行的命令，可以添加 `--dry-run`：

```bash
python benchmark_batch.py --mode all \
    --device cuda --dtype fp32 \
    --with-backward --accept-grade S \
    --output-dir results/batch --dry-run
```

预览不会运行算子，也不会写入测试结果；它展示计划命令，不代表基准或精度检查已经通过。

### 从 TXT 指定要测试的算子

TXT 每行写一个相对于 `--operator-dir` 的算子文件名，也可以省略 `.py`。空行和以 `#` 开头的注释会忽略，执行顺序与清单顺序一致。例如创建 `selected_operators.txt`：

```text
# 本轮选择的算子
CFConv.py
ChargePredictQEq
GraphTransformerConv.py
```

然后执行：

```bash
python benchmark_batch.py --mode all \
    --operator-dir ../operators --operator-list selected_operators.txt \
    --device cuda --dtype fp32 --with-backward --skip-accuracy-gate \
    --warmup 20 --iterations 100 --output-dir results/selected_batch
```

清单中的重复项、文件不存在、非 `.py` 文件或 JAX 算子会直接报错，避免静默漏测或重复测试。本轮实际采用的清单仍会写入结果目录中的 `operator_files.txt`。

Precious3 的两个模态投影测例已按输入用途区分命名：
`Precious3TextModalEmbeddingProjection.py` 使用 1536 维文本模态输入，
`Precious3KGModalEmbeddingProjection.py` 使用 128 维 KG/基因模态输入。
两者不是重复文件，应分别测试；旧名称不再出现在当前清单中。

## 3. 分阶段操作：分别执行哪些命令

分阶段方式适合先集中生成 CPU 基准，再到目标 GPU 环境执行验证和性能。三步须保持 **结果根目录、算子目录、seed、前后向范围**一致；第 2、3 步还须保持目标设备、dtype 和评分配置一致。

### 第一步：批量生成对齐基准及梯度（按 dtype）

```bash
python benchmark_batch.py --mode golden \
    --dtype fp32 --with-backward \
    --output-dir results/batch
```

这一阶段把输入/权重按 `--dtype` 量化后在 **CPU FP64** 上计算参考，再把输出窄化回该 dtype，不执行 GPU 性能测试。golden 按 dtype 独立、不跨 dtype 复用。成功的每个算子生成：

```text
results/batch/forward_backward/golden/<算子名>/
├── case.pt          # 被测 dtype 量化的输入、初始权重/缓冲区和公开 Tensor 属性
├── outputs.pt       # CPU FP64 计算后窄化回被测 dtype 的前向输出
├── gradients.pt     # 同样窄化回被测 dtype 的输入梯度和模型参数梯度
└── meta.json        # 源文件/输入状态哈希、seed、reference_dtype=float64、target_dtype、aligned 等
```

`gradients.pt` 包含 `inputs` 和 `parameters` 两部分。没有参数的算子，参数梯度部分可以为空；某个输入未参与可微路径时，其梯度可能为 `None`。如果算子完全没有可微输出，要求 `--with-backward` 会记录错误，不会制造梯度文件。

### 第二步：批量进行精度分级

```bash
python benchmark_batch.py --mode validate \
    --device cuda --dtype fp32 \
    --with-backward --accept-grade S \
    --output-dir results/batch
```

这一阶段读取第一步同 dtype 的对齐基准，在 GPU 上计算 FP32 结果。输出包含前向评级、梯度评级、整体评级、误差指标和是否达到验收门槛。没有有效基准（含 target_dtype 不匹配）的算子会跳过并记录原因。

结果位置：

```text
results/batch/forward_backward/accuracy/cuda/fp32/<算子名>.json
```

### 第三步：批量进行性能测试

```bash
python benchmark_batch.py --mode performance \
    --device cuda --dtype fp32 \
    --with-backward --accept-grade S \
    --warmup 20 --iterations 100 \
    --output-dir results/batch
```

这一阶段**不会重新进行精度测试**，而是检查第二步已有结果是否匹配当前配置、是否达到 S。通过后才计时。当前参数测量的是 **前向＋反向**，而不是仅前向。

结果位置：

```text
results/batch/forward_backward/perf/cuda/fp32/<算子名>.json
```

每个阶段完成后都会自动生成阶段 summary；存在可汇总结果时同时生成报告 JSON/CSV，无需手工调用汇总脚本。

如果性能测试不应受精度等级限制，可以显式跳过性能门禁：

```bash
python benchmark_batch.py --mode all \
    --device cuda --dtype fp32 --with-backward \
    --accept-grade B --skip-accuracy-gate \
    --warmup 20 --iterations 100 --output-dir results/batch
```

此时仍会执行精度校验并保存精度 JSON，但 C/F 或低于 B 的算子也会继续测性能。批量最终退出码仍可能因精度阶段不达标而为 `1`，应以 `perf/` 文件和性能报告判断性能是否成功。

## 4. 运行结束后，先看哪些结果

使用第 2 节的 `--mode all` 后，目录结构如下：

```text
results/batch/forward_backward/
├── operator_files.txt
├── golden/
│   └── <算子名>/                 # case.pt、outputs.pt、gradients.pt、meta.json
├── accuracy/cuda/fp32/
│   └── <算子名>.json             # 详细精度指标和各输出/梯度的等级
├── perf/cuda/fp32/
│   └── <算子名>.json             # 延迟和显存
├── logs/
│   ├── golden/<算子名>.log
│   ├── accuracy/cuda/fp32/<算子名>.log
│   └── perf/cuda/fp32/<算子名>.log
└── reports/cuda/fp32/
    ├── all.summary.json         # 所有阶段的状态，包含失败和跳过
    ├── all.report.json          # 合并后的精度/性能结果
    └── all.report.csv           # 便于用表格查看的摘要
```

**建议按下面顺序看：**

1. `all.summary.json`：先确认哪些算子完成了哪些阶段、哪些失败或跳过。
2. `all.report.csv`：查看各算子的精度等级、误差和性能。
3. `accuracy/.../<算子名>.json`：查看前向/梯度的详细评级、每个输出的达标比例。
4. `logs/.../<算子名>.log`：定位运行错误；无有效基准时也查看 `golden/<算子名>/error.json`。

查看 summary 的命令：

```bash
python -m json.tool results/batch/forward_backward/reports/cuda/fp32/all.summary.json
```

分阶段运行时，文件前缀改为相应的 `golden`、`validate`、`performance`：

| 运行方式 | 首先查看的文件（位于 `reports/cuda/fp32/`） |
|---|---|
| `--mode golden` | `golden.summary.json`；不生成精度/性能报告 |
| `--mode validate` | `validate.summary.json`、`validate.report.json/csv` |
| `--mode performance` | `performance.summary.json`、`performance.report.json/csv` |
| `--mode all` | `all.summary.json`、`all.report.json/csv` |

性能阶段的报告会带入匹配的精度记录，但只包含本阶段实际选择的测试项。**缺少基准、未过精度门槛的算子应在 summary 中核查，不能仅靠 report 的行数判断覆盖率。** 没有任何可汇总结果时，可以只有 summary。

### 状态如何理解

| summary 中的状态 | 含义 |
|---|---|
| `success` | 当前阶段成功；Smoke 的 success 不代表精度通过 |
| `reused` | 复用了兼容的 CPU FP64 基准 |
| `below_accept_grade` | 已完成分级，但没有达到本轮的验收门槛 |
| `error` | 导入、依赖、内存、CPU FP64 适配、执行或输出结构等错误，查看日志 |
| `skipped_no_valid_golden` | 没有当前配置可用的 CPU FP64 基准 |
| `skipped_accuracy_gate` | 精度结果缺失、配置不匹配、未评级或等级不足，跳过性能 |
| `needs_statistical_test` | 随机输出需要分布检验，当前未给出数值等级 |
| `not_evaluated` | 没有可评级输出 |

summary 的 `stage_status_counts` 统计的是**阶段记录数**，不是去重后的算子数量。一个算子可能有多条记录。

批量脚本会继续执行其他算子；完成后若存在失败、未达标或跳过，整体退出码为 `1`。这不等于整批任务未执行。单算子脚本另有退出码：`0` 成功/达标，`1` 运行错误，`2` 未达验收等级，`3` 未评级。

### 汇总结果示例

以下是合并报告的字段示意，数值不是实测值，也不能只凭这些最大/均值指标反推等级：

```json
[
  {
    "framework": "pytorch",
    "op": "CFConv",
    "dtype": "float32",
    "device": "cuda",
    "with_backward": true,
    "accuracy_grade": "S",
    "passed": true,
    "metrics": {
      "max_atol": 0.00000002,
      "max_rtol": 0.0000008,
      "mean_atol": 0.000000001,
      "mean_rtol": 0.0000001,
      "cosine_similarity": 0.99999999,
      "kernel_time_us": 80.0,
      "mean_time_us": 82.0,
      "p95_time_us": 90.0,
      "peak_memory_mib": 120.5
    },
    "exec_eff": null
  }
]
```

所有 `op` 名称均不带 `.py`。单次结果保留 `operator` 别名。CSV 是摘要，完整的梯度评级在单算子精度 JSON 的 `gradient_evaluation` 中；顶层 `metrics` 是前向数值误差，整体 `accuracy_grade` 包含梯度检查结果。

## 5. 改测前向、其他 dtype，或继续已有测试

### 只测前向，不生成梯度文件

```bash
python benchmark_batch.py --mode all \
    --device cuda --dtype fp32 --accept-grade S --execution-mode eager \
    --output-dir results/batch
```

不加 `--with-backward`，结果自动放在 `results/batch/forward/`。不会生成 `gradients.pt`，性能只测前向。前向与前向＋反向使用不同子目录，不能混用基准和精度记录。

若需要了解全部 92 个算子的前向覆盖情况，应单独跑这一组；含梯度测试可能因为部分算子没有可微输出而失败。

### 换成 FP16/BF16

对齐 golden 按 dtype 独立生成，**不能跨 dtype 复用**：换 fp16/bf16 须为该 dtype 重新生成对齐 golden（输入/权重量化到该 dtype、CPU FP64 计算、输出窄化回该 dtype），再验证和测性能。以下示例选择至少 B 级作为 FP16 验收门槛：

```bash
# 先生成 fp16 对齐 golden
python benchmark_batch.py --mode golden --dtype fp16 --with-backward --output-dir results/batch_fp16

python benchmark_batch.py --mode validate \
    --device cuda --dtype fp16 --with-backward --accept-grade B \
    --output-dir results/batch_fp16

python benchmark_batch.py --mode performance \
    --device cuda --dtype fp16 --with-backward --accept-grade B --execution-mode eager \
    --output-dir results/batch_fp16
```

BF16 用 `--dtype bf16`，目标 FP64 用 `--dtype fp64`，各自生成对应 dtype 的对齐 golden（建议用独立输出目录）。`--mode all` 会自动按当前 dtype 生成/复用对齐 golden。

### 重跑与结果复用

- 再次运行 `all` 或 `golden` 时，兼容的对齐 golden 会复用。兼容检查包含源文件、seed、目标 dtype（`target_dtype`）、前后向范围等；重放时还会校验输入状态文件哈希。不同 dtype 的 golden 不互相复用。
- `all` 会重新执行精度和符合门槛的性能测试；不会因为旧的精度 JSON 已存在就自动跳过。
- 修改源文件或 seed 后，应使用新的 `--output-dir`；已有且不匹配的 golden 不会被覆盖成新基准。
- 旧版 GPU/FP32 golden 需要重新生成；之前单算子示例的 `results/golden/CFConv` 不会自动迁移到批量目录。
- 本轮报告只汇总本轮选取的记录。旧原始结果文件可能仍在目录中，判断本轮进度应以本轮 summary/report 为准；要保留完整实验历史，使用新的结果根目录。
- `--device cuda` 和 `--device cuda:0` 的路径标签不同，分阶段时保持写法一致；`cuda:0` 对应的目录标签为 `cuda_0`。

### 常用参数

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--operator-dir` | 上一级 `operators/` 目录 | 指定要扫描的算子目录 |
| `--operator-list` | 不启用 | TXT 清单，每行一个相对于 `--operator-dir` 的算子文件名 |
| `--mode` | `all` | `all`、`golden`、`validate`、`performance` |
| `--device` | `cuda` | 待测设备；golden 计算固定用 CPU |
| `--dtype` | `fp32` | 待测精度；golden 按此 dtype 对齐生成（量化输入/权重 + FP64 计算 + 输出窄化） |
| `--with-backward` | 不启用 | 开启梯度生成/校验及前向＋反向计时 |
| `--accept-grade` | 配置 `grades.accept_grade`（默认 B） | 验收门槛，取值须在配置等级 ladder 内 |
| `--output-dir` | 脚本目录下 `results/batch` | 各阶段共同的结果根目录 |
| `--warmup` / `--iterations` | `20` / `100` | 性能预热/测量次数 |
| `--seed` | `42` | 初始化种子，基准阶段与后续阶段保持一致 |
| `--timeout` | 不限时 | 每个算子每个阶段的秒数上限，例如 `--timeout 1800` |
| `--dry-run` | 不启用 | 只预览命令，不执行、不写文件 |

更换评分配置可用 `--policy <json>`；应更新配置里的版本号，并重新进行精度验证。`--atol/--rtol` 已停用，正式分级使用策略文件。

## 6. Smoke 与单算子入口各自用于什么

| 脚本 | 用途 | 是否生成梯度文件 |
|---|---|---|
| [benchmark_batch.py](benchmark_batch.py) | 完整批量测试或分阶段批量测试 | golden 阶段加 `--with-backward` 时生成 |
| [run_smoke_tests.sh](run_smoke_tests.sh) | 批量导入、初始化和一次前向检查 | 不生成 |
| [benchmark_operator.py](benchmark_operator.py) | 单个算子的定位、验证或计时 | golden 模式加 `--with-backward` 时生成 |
| [discover_operators.py](discover_operators.py) | 只生成非 JAX 清单和 manifest | 不生成 |
| [summarize_results.py](summarize_results.py) | 手工合并已有精度/性能结果 | 不生成；批量主流程会自动调用 |

### 可选：先跑一次 Smoke

```bash
bash run_smoke_tests.sh \
    ../operators \
    cuda fp32
```

位置参数为 `[算子目录] [设备] [dtype]`，默认 `../operators/` 目录、`auto`、`fp32`。上述命令的结果为 `results/smoke/cuda/fp32/`，日志为 `results/logs/smoke/cuda/fp32/`；设备和 dtype 会分别进入路径。**这里仍是原始输入规模，并非自动缩小的小测例。** Smoke 不生成 golden、不分级、不计时，也不自动筛选 `benchmark_batch.py` 的算子。

`benchmark_batch.py` 会自行扫描目录，不需要先手工生成清单。如果仅需查看清单，可执行：

```bash
python discover_operators.py --operator-dir ../operators
```

### 定位单个算子的精度问题

例如已有批量生成的 CFConv 基准，可单独验证并把结果写到独立位置：

```bash
python benchmark_operator.py \
    --file ../operators/CFConv.py \
    --mode validate --device cuda --dtype fp32 --with-backward \
    --golden results/batch/forward_backward/golden/CFConv \
    --accept-grade S --output results/debug/CFConv.accuracy.json
```

这个调试输出不会自动替换批量目录中的精度记录。要让后续批量性能使用更新后的验证结果，应重新运行批量 `--mode validate`。

## 7. 精度如何计算和分级

策略配置：[accuracy_policy.json](../accuracy_policy.json)（默认多等级 S/A/B/C/F）、[accuracy_policy_passfail.json](../accuracy_policy_passfail.json)（单容差 pass/fail 示例）；schema 与加等级方法见 [ACCURACY_POLICY.md](../ACCURACY_POLICY.md)；实现：[accuracy_grading.py](accuracy_grading.py)。等级名称、每等级每 dtype 的 `(atol, rtol, fraction)` 三元组均由配置定义，加等级只需改配置。

```text
absolute_error[i] = |test[i] - ref[i]|
relative_error[i] = absolute_error[i] / max(|ref[i]|, epsilon)
matched[i] = absolute_error[i] <= Atol + Rtol * |ref[i]|
```

每个输出张量按配置的容差等级（默认 S/A/B）best-first 检查，取第一个满足**自身达标比例门槛**（默认 99.9%，可按等级/dtype/前向梯度侧别配置）的等级。默认 1000 个元素允许 1 个离群点，999 个不允许。多个输出取最差等级；有梯度检查时，整体取前向与梯度中的较差等级。

每格为 `(Atol, Rtol)`：

| dtype | S | A | B |
|---|---|---|---|
| FP32 | `(1e-8, 1e-6)` | `(1e-7, 1e-5)` | `(1e-6, 1e-4)` |
| FP16 | `(1e-5, 1e-3)` | `(1e-4, 2e-3)` | `(1e-3, 1e-2)` |
| BF16 | `(1e-5, 1.6e-2)` | `(1e-4, 3.2e-2)` | `(1e-3, 5e-2)` |
| FP64 | `(1e-16, 1e-14)` | `(1e-14, 1e-12)` | `(1e-12, 1e-9)` |

有限结果未达到 B 时判 C。原标准 FP64 的 B 上限与 C 下限存在空档，本实现用“未达 B 即 C”补齐。非预期 NaN/Inf、无穷掩码不匹配，或未达到 B 的意外全零坍塌判 F；原文“大量”未量化，本实现对任意非预期非有限值采用 F。这些落地口径不修改标准原文。

### 误差、梯度与参考的口径

- 参考默认按被测 dtype 对齐：输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype；比较在 FP64/complex128 容器里做精确减法，两边同网格，隔离实现误差（剔除输入量化与输出表示误差），保留复数虚部。
- `max_atol/max_rtol` 是所有浮点输出中的最大绝对/相对误差；`mean_atol/mean_rtol` 按有限元素数加权。
- `cosine_similarity` 是各非零输出向量余弦相似度的最小值；零向量报告 `null`。原标准未设置余弦阈值，所以它是报告指标，不单独决定等级。
- 相对误差显示的 epsilon：FP32/FP16/BF16 为 `1e-30`，FP64 为 `1e-300`；分级仍用原始组合容差公式。
- 每输出的 `pass_fractions` 给出各容差等级达标比例，`grade_fractions` 给出各等级门槛。整数/布尔输出严格相等：全部相等为 `integer_match_grade`（默认 S），否则 `integer_mismatch_grade`（默认 C），不计算浮点容差评级。
- 梯度使用全 1 的上游梯度计算；不是在运行完整训练任务，也不包含优化器更新。
- golden 保存前向前的数据，目标设备复用原始输入和初始模型状态，避免随机重建或原地修改导致不一致。
- CPU FP64 不支持、参考出现 NaN、输出被源码强制降回低精度时记录错误，不自动改用 GPU/FP32。若原始 `get_inputs()` 只生成 BF16 数据，将其转为 FP64 不会恢复已经丢失的信息。
- FP64 输入/参数不保证源码中的每个中间运算均为 FP64；脚本检查浮点输出类型，中间的硬编码降精度仍需逐算子审计。

### 特殊规则和目前范围

- **零值和无穷掩码**：合法全零不判 F；相同位置、相同符号的 Inf 可作为合法掩码，排除在误差统计之外。空张量不参与评级；没有可评级输出时为 `not_evaluated`。
- **FTZ**：目标为零、参考非零且小于目标 dtype 的最小正规数、绝对误差 `<1e-7` 时允许 A/B 通过；S 仍按正常阈值。相对误差照实报告。
- **超越函数**：经过确认的算子可显式用 `--transcendental-factor 2` 或 `3` 放宽 A/B 的 Atol/Rtol，S 不变。默认 1；不因融合算子包含 Softmax/GELU 就自动放宽整体阈值。
- **随机采样**：随机 `multinomial` 版本未纳入当前标准算子清单，因为它需要专用的分布统计检验，不能使用逐元素 golden 评级。当前清单保留确定性的 `Precious3GeneLogitsTopKSampling.py`。
- **PINN**：`NavierStokesPINNResidual` 前向内部需要 autograd，已单独启用梯度；它的一/二阶导数属于前向计算内容。再加 `--with-backward` 会进一步对输出做反向。
- **未实现项目**：FP8/FP4 的专用量化/缩放/模拟路径、独立 IEEE 754 硬件探测用例、镜像交付、多机调度 CLI。它们不会被报告为通过。

## 8. 性能指标与执行效率

普通前向关闭梯度记录；含反向或 PINN 内部微分时保留必要的计算图。输入复制、清梯度和已知 PINN 状态重置在计时外完成，每轮使用新输入，避免原地修改和梯度累积污染重复测试。

| 字段 | 计算方法/单位 |
|---|---|
| `kernel_time_us` | 单次执行时间中位数，微秒；偶数样本取两个中间值平均 |
| `mean_time_us` | 单次执行时间平均值，微秒 |
| `p95_time_us` | 按 nearest-rank 取 P95，100 次时取排序后第 95 个值 |
| `wall_time_us` | 同步后的墙钟时间中位数，微秒 |
| `peak_memory_mib` | CUDA 测量阶段峰值已分配显存，MiB；包括驻留模型和输入 |

CUDA 用 Event 测当前流上整个 `Model.forward` 或前向＋反向的时间，并同步；CPU 用 `perf_counter`。`kernel_time_us` 沿用标准字段名，但 CUDA 测的是整个片段的流时间，可能包含提交间隙，不是 profiler 中各 kernel 耗时的简单求和。两类计时方法在结果里明确区分，不直接相除计算效率。

精度与性能均显式关闭 TF32 和 cuDNN benchmark。CUDA 峰值统计在预热结束后重置，不把预热峰值直接作为测量阶段峰值。

### 为什么 exec_eff 默认是 null

CPU FP64 golden 是**精度参考**，还不是**参考芯片的性能数据**。批量入口目前未接收性能基准目录，所以输出 `exec_eff: null`。

若要计算效率，先在参考芯片用相同 golden、目标 dtype 和前/反向范围生成性能 JSON，再通过单算子入口传入：

```bash
python benchmark_operator.py \
    --file ../operators/CFConv.py \
    --mode performance --device cuda --dtype fp32 --with-backward \
    --golden results/batch/forward_backward/golden/CFConv \
    --baseline-result baseline_chip/CFConv.fp32.backward.perf.json \
    --output results/debug/CFConv.efficiency.json
```

`exec_eff = 参考芯片时间 / 待测芯片时间 × 100%`。例如参考 100 us、待测 80 us，效率为 `125.00%`。脚本核对 op、dtype、case_id、前后向范围和计时口径一致；不能用 CPU FP64 golden 的耗时替代性能基准。当前没有 DSL 实现，该比值用于两份原生实现性能结果的比较。

## 9. 脚本验证与覆盖率说明

本目录的 `test_accuracy_grading.py` 和 `test_benchmark_batch.py` 用于评分边界及批量调度的合成数据检查，不会加载真实 AI4S 算子。它们不能替代使用者实际执行上述流程。

功能支持率需要预先确定 `(算子、dtype、shape、前后向范围)` 测试矩阵，以满足相应验收条件的用例数作为分子。当前报告不在缺少完整测试矩阵时自动推算“92 个算子的支持率”；运行错误、未评级和未测试项都应保留在覆盖统计中。

## 10. 指定 GPU 与多卡任务并行

`--device cuda:2` 可直接选择物理 GPU 2；更推荐用 `CUDA_VISIBLE_DEVICES=2 --device cuda`，因为进程内设备会重新编号。多卡时可以手工分配不重叠的算子子目录，也可以使用 `run_multi_gpu_batch.sh` 自动轮询分片。这个脚本为每张卡启动一个独立批量进程，并为每个进程设置不同 `--output-dir`；它不执行单算子的 DDP/模型并行。示例见[总 README](../README.md) 的“指定 GPU 与多卡并行运行”。

## 11. 一条命令使用 8 张卡

`run_multi_gpu_batch.sh` 会把非 JAX 算子轮询分成 8 组，每组绑定一张 GPU，8 个批量进程同时执行；同一个算子只会在其中一张卡上执行：

```bash
cd /mnt/shared-storage-user/ailab-sys/chenyuxiao/Operate/ai4s_op/ai4s_operator_tests_update/pytorch
bash run_multi_gpu_batch.sh ../operators results/batch_8gpu fp32 B 0,1,2,3,4,5,6,7
```

第 1～5 个位置参数依次为算子目录、结果目录、dtype、精度验收等级和 GPU 编号列表，均有默认值。脚本为每张卡创建独立的 `gpu_<编号>/` 结果目录，完成后生成：

```text
results/batch_8gpu/
├── gpu_0/ ... gpu_7/       # 各卡完整 golden/accuracy/perf/summary
├── logs/worker_gpu_*.log
├── multi_gpu.report.json
├── multi_gpu.report.csv
└── multi_gpu.summary.json
```

如果只测前向，可执行 `EXECUTION_MODE=eager WITH_BACKWARD=0 bash run_multi_gpu_batch.sh ...`。如果 8 卡性能都要测试而不受精度等级门禁限制，可执行 `SKIP_ACCURACY_GATE=1 bash run_multi_gpu_batch.sh ...`。这是一种不同算子之间的任务并行，不是把同一个算子拆到 8 张卡上；详见总 README 的分布式边界说明。
