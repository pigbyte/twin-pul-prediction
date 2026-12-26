# Twin PUL 底物预测代码

本仓库提供论文分析源码、配置、依赖和校验清单。原始数据、折号、逐样本预测、权重、结构、实验产物和稿件均未随代码发布。公开源码可检查完整性，单独下载后无法复现论文数值。

在仓库根目录运行以下命令。源码检查只使用 Python 标准库，不训练模型，也不写入结果。

```sh
python -B run.py --help
python -B run.py source
```

完整分析使用独立的本地归档。根目录 [manifest.csv](manifest.csv) 和 [子目录清单](PUL-GitHub/provenance/repository_sha256.csv) 分别以仓库根目录和 `PUL-GitHub/` 为基准。`source` 行对应发布文件，`external` 行只记录外部输入的相对路径、大小和校验值。请使用可信、有权使用的原始归档。部分旧脚本读取包含 Python 对象的 NumPy 文件。不要将未知来源的缓存交给这些脚本。

顶层实验命令会先核对两份清单。备齐归档后，可用 `python -B run.py check --out runs/check01` 复核冻结预测。只分析双胞胎配对时，可按 [英文说明](README.md) 的独立入口准备六个文件，无需整套归档。依赖以本地 Windows、CPython 3.14.2 和 CPU 环境为准。

[分析索引](TABLES.md) 列出了论文与代码的对应关系。固定 L7+L12、由 Mean 内折选层后应用 MIL、由 MIL 内折选择中间层或自由选择层对，是不同的评估方案。S10 的跨折校准存在训练重叠。表 2 和 S16 使用各自的嵌套校准。S12 原始 Rule C 的空间评分模型可能见过当前测试折，双重排除的敏感性分析位于 `diagnose.py`。请同时报告选择方式与评估分母。
