# 量化粒度与算子误差

**为何保留静态逐通道方案？**

固定 BF16 历史，按 16 条输入等权统计 768 个解码位置。动态逐头、静态逐通道和混合策略的平均 KL 分别为 0.004415、0.001109 和 0.001059 nat。混合策略相对逐通道只在 8/16 条输入上更低，配对区间跨零。

最终对 K、V 分开按层、KV 头、通道使用静态步长。真实整数乘法对照中，只量化 KV、增加查询量化、再增加注意力概率量化的相对 L2 误差分别为 2.32%、4.08%、5.52%。保留 BF16 查询和高精度归约。

[校准统计](data/calibration.txt) · [KL 与 Top-1](data/distribution.txt) · [算子误差](data/operator_summary.txt) · [量化参考实现](../../int8kv/) · [校准与 PyTorch 原型](reference/)

reference 目录提供通用 PyTorch 对照脚本，依赖根目录的 int8kv 包。该原型的默认样本数、输出文件和评分环境与正式验收存在差异。正式验收使用 src 内的冻结快照，校准张量不随仓库分发。

第七条校准对照提示词包含 100 条随机生成的检索记录。[输入清单](raw/calibration/run.json)保存种子和校验值，使用[提示词生成器](../../int8kv/prompts.py)可逐字重建。

## 源码与原始记录

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 固定前缀分布 | EXP08 | [distribution](src/distribution/) | [EXP08_results.zip](raw/EXP08_results.zip) |
| 量化范围消融 | EXP10 | [operator_ab](src/operator_ab/) | [EXP10 明文记录](raw/operator_ab/) |
| 64 样本校准 | EXP05 | 原运行入口缺失 | [EXP05 明文记录](raw/calibration/) |

[全部汇总表](data/) · [复核与运行](../../docs/reproduce.md) · [返回首页](../../README.md)
