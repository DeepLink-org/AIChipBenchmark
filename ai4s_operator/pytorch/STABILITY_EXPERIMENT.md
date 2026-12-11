# 性能稳定性实验

本地实验使用固定源码、输入和 GPU，比较跨轮 `mean_time_us` 的样本 CV；CV ≤ 3% 为本次建议门槛。
不进行精度分级，不使用最大偏离决定通过，不做 CPU 独占。

新增参数可用于 `benchmark_operator.py --mode performance` 和批量性能测试：

```bash
python benchmark_operator.py --file ../operators/CFConv.py \
  --mode performance --device cuda --dtype fp32 --with-backward \
  --golden /path/to/existing/golden/CFConv \
  --experimental-graph-options --graph-repeats 10 --warmup 20 --warmup-seconds 0.5 \
  --iterations 100 --output /path/to/new/performance.json
```

- `--graph-repeats K`：一张 Graph 捕获 K 份相同用例的前向及反向，一次 replay 执行全部 K 份。
  使用独立输入、模型状态和梯度缓冲，重置在计时外。K=1 保留原有执行方式。
  K>1 会扩大工作集、改变缓存行为并增加显存用量，因此不能将均值变化全部归因于 CPU 提交。
- `--warmup-seconds 0.5`：除至少 `--warmup` 次重放外，累计 Event 测得的重放时间至少 0.5 秒。
  记录实际重放次数、GPU 时长和墙钟时长；超过 120 秒墙钟仍未完成则明确报错。
- 每轮保留 100 个完整样本。K>1 时 `mean_time_us` 是整张 Graph 的 Event 耗时除以 K 后的均值，
  表示每次执行的组平均成本；P95 同样是组平均样本的 P95，不是单次调用延迟 P95。
  原始整组 Event/墙钟时间保存于 `samples.group_device_elapsed_us/group_wall_us`。

默认 K=1、时长预热为 0，不改变原有默认设置。实验不回退 Eager。

四组实验：A(K=1/20次预热)、B(自适应K/20次预热)、C(K=1/0.5秒预热)、D(自适应K/0.5秒预热)。
固定次数预热按重放次数计，因此 B 的预热工作量更大，不能仅凭 B 对 A 将改善全部归因于提交减少；
同时考察预热累计时长相当的 D 对 C。每组 5 轮，顺序平衡交错，保留命令和负载遥测。

先对原来波动的 5 个算子做 K=1/10/100 的试验。完整测试按原平均耗时选择
`K=min(100,max(1,ceil(1000/原平均微秒)))`；K 在全部轮次固定。
试验发现失败时按预定顺序选择已验证可运行的较小 K，并记录原因，不在运行中静默回退。
长算子 K=1 时不应声称 B/D 存在批量重放收益。

另外对原来波动的 5 个算子在 A/D 下每轮采集 500 次，比较前 100 与全部 500 个样本的均值跨轮 CV。
这两者来自同一次运行、并非独立实验，额外采样的时间覆盖也不同。
中位数、两端各截去 5% 的均值仅作诊断，全部原始点保留。

报告应区分：可比且稳定、可比但波动、执行失败/配置不一致；独立列出 5 个原波动算子与 95 个对照。
同时报告 CV 连续数值和绝对标准差，避免只比较通过率。共享环境下负载关联不等同于因果证据。
