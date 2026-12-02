# AI4S 算子源码

本目录平铺保存全部 AI4S 算子 `.py` 源文件，当前共 **312 个**算子：307 个 PyTorch，5 个 JAX（包含初始核心 97 个测例以及后续扩充的 AI4S 专项候选、KernelSwift 与 FFT 算子，已去重合并）。

所有文件均提供 `Model`、`get_init_inputs()`、`get_inputs()` 接口。`HEALPixPaddingConv2d` 仅在说明中提到 jaxtyping，归入 PyTorch；`GraphTransformerConv` 额外依赖 `torch-geometric`；部分算子支持可选 `profile_name` 参数以切换不同输入规模（无参调用默认使用兼容配置）。

- [测试总入口、目录与路径说明](../README.md)
- [PyTorch 完整测试流程](../pytorch/README.md)
- [JAX 完整测试流程](../jax/README.md)
- [算子索引元数据](../metadata/operator_index.csv)
- [共享精度分级配置](../accuracy_policy.json)

两套工具默认从本目录非递归扫描源文件，也可通过 `--operator-dir` 指向其他目录，或通过 `--operator-list ../pytorch/lists/<subset>.txt` 选择指定子集（`core_v1.txt` / `ai4s_200.txt` / `kernelswift.txt` / `fft.txt`）。具体测试由使用者执行。
