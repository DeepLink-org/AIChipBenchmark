# 精度分级标准配置说明（accuracy_policy.json）

精度判定完全由配置文件驱动：等级名称、每等级每 dtype 的 `(atol, rtol, fraction)` 三元组、达标比例门槛都在 policy 里定义，改标准 / 加等级不需要改代码。默认 `accuracy_policy.json` 为飞书 wiki「算子计算准确性分级标准」（S/A/B/C/F）；`accuracy_policy_docx.json` 为智源「编译器与算子库 v6」合格制（pass/fail）示例。用 `--policy <file>` 切换。

## 参考口径（默认对齐，docx §2.4.1）

golden 生成默认按被测 dtype 对齐：

```
输入 + 权重 → 量化到被测 dtype → CPU 上转 FP64 计算 → 输出窄化回被测 dtype = golden
设备：同精度同输入计算 → 输出被测 dtype
比较：两边同网格，隔离实现误差（剔除输入量化 + 输出表示误差）
```

每个 dtype 独立 golden（meta 带 `target_dtype`），不跨 dtype 复用。fp32 时输入量化为恒等、输出窄化可忽略，与旧 FP64 参考等价。

## 配置字段

| 字段 | 含义 |
|------|------|
| grades.order | 等级从优到劣顺序，如 ["S","A","B","C","F"] |
| grades.tolerance_grades | 由容差阈值定义、参与判级的等级（best-first），如 ["S","A","B"] |
| grades.fail_grade | 所有容差等级都不达标时的等级（如 C） |
| grades.fatal_grade | NaN/Inf/全零坍塌等致命等级（如 F） |
| grades.accept_grade | 默认验收门槛（≥此级算达标），可被 --accept-grade 覆盖 |
| grades.integer_match_grade / integer_mismatch_grade | 整数/bool 输出严格判等的两级 |
| thresholds[dtype][grade] | 每等级容差：{"atol":.., "rtol":.., "fraction":..}；也兼容旧 [atol, rtol]（fraction 回退全局） |
| required_fraction | 全局默认达标比例（0.999）；等级未自带 fraction 时用 |
| required_fraction_by_dtype | 按 dtype 覆盖默认比例（可选） |
| required_fraction_by_side | 按 forward/gradient 覆盖默认比例（可选，用于前向/梯度解耦） |
| relative_error_epsilon[dtype] | 相对误差分母 clamp，防除零 |
| ftz_absolute_error_limit | FTZ 豁免绝对误差上限（0 关闭） |
| ftz_apply_grades | FTZ 豁免计入哪些等级（默认除最优级外） |
| transcendental_relax_grades | --transcendental-factor 2/3 放宽哪些等级（默认除最优级外） |
| operator_overrides[op].atol_scale | docx 归约调整系数：判据 \|err\| ≤ atol×atol_scale + rtol×\|ref\|，按算子归约规模登记 |
| operator_overrides[op].requires_autograd_forward | 前向需建梯度图 |
| operator_overrides[op].comparison | statistical_required 时标 needs_statistical_test（随机类） |

判级逻辑：对每个容差等级按 `|err| ≤ atol + rtol×|ref|` 统计达标元素比例，取**第一个满足自身 fraction 门槛**的等级（best-first）；都不满足 → fail_grade；致命 → fatal_grade。overall = worst(前向, 梯度)。

## 加一个新等级（只改配置）

例如在 S 与 A 之间插入 A+（atol 5e-8 / rtol 5e-6 / fraction 0.99）：

```json
{
  "grades": {
    "order": ["S", "A+", "A", "B", "C", "F"],
    "tolerance_grades": ["S", "A+", "A", "B"]
  },
  "thresholds": {
    "fp32": {
      "S":  {"atol": 1e-8, "rtol": 1e-6, "fraction": 0.999},
      "A+": {"atol": 5e-8, "rtol": 5e-6, "fraction": 0.99},
      "A":  {"atol": 1e-7, "rtol": 1e-5, "fraction": 0.999},
      "B":  {"atol": 1e-6, "rtol": 1e-4, "fraction": 0.999}
    }
  }
}
```

每个等级的 fraction 相互独立——可以让 S 卡 0.999、A+ 卡 0.99、B 卡 0.95，互不影响。

## 兼容智源 docx 合格制

`accuracy_policy_docx.json`：单等级 pass、fraction 1.0（逐元素全过）、单容差（atol 1e-4 + 每 dtype rtol），fail 即不合格。归约算子用 `operator_overrides[op].atol_scale` 登记调整系数。

## 前向 / 梯度解耦

`required_fraction_by_side: {"forward": 0.999, "gradient": 0.99}` 可让梯度门槛独立放宽（等级未自带 fraction 时生效），缓解 backward 累积舍入导致的系统性误杀。
