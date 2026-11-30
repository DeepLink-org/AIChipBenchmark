# AI4S 算子源码

本目录由原 `4个领域AI4S融合算子整理_数据表_表格_附件/` 迁移并重命名而来，保存 100 个原始 `.py` 文件：95 个 PyTorch，5 个 JAX。迁移未修改这些源文件的内容。

所有文件提供 `Model`、`get_init_inputs()`、`get_inputs()`。`HEALPixPaddingConv2d` 仅在说明中提到 jaxtyping，归入 PyTorch；`GraphTransformerConv` 额外依赖 torch-geometric。

- [测试总入口、目录与路径说明](../README.md)
- [PyTorch 完整测试流程](../pytorch/README.md)
- [JAX 完整测试流程](../jax/README.md)
- [原始测试标准](../算子.md)
- [共享精度分级配置](../accuracy_policy.json)

两套工具默认从本目录扫描源文件，也可通过 `--operator-dir` 指向其他目录。具体测试由使用者执行。
