# 任务质量与长上下文

**数学、代码与精确检索的结论是否一致？**

**真实引擎。** GSM8K 新样本 256 题，BF16 与 Cached 各答对 233 题，双方各有 3 题独对。512 与 4,096 token 合成检索同分，8,064 token 下分别为 50/50 和 42/50。8 处差异均为格式正确但数字错误，配对双侧精确检验 p = 0.0078125。每个长度的档案独立构造，不能用这些测点设定通用安全长度。

[数学逐题记录](data/gsm8k.csv) · [150 对检索结果](data/EXP28_retrieval.csv) · [档案生成和判分](../decode/src/profile/protocol28.py) · [检索与性能共享的原包](../decode/raw/EXP28_results.zip)

**Transformers 数值模拟。** 在 BF16 写入前量化再还原 K、V，每种策略独立贪心生成。下表按同题对照。动态逐头 TH_A 按 token 和头确定步长。静态逐通道 CH_A 采用 64 条训练样本校准。

| 测试 | BF16 | TH_A | CH_A |
|---|---:|---:|---:|
| [GSM8K 128 题](data/EXP09_scores.csv) | 114 | 112 | 115 |
| [HumanEval 164 题](data/HumanEval_scores.csv) | 133 | 134 | 132 |

HumanEval 使用聊天模板、完整函数抽取、单次贪心 Pass@1。原始评分与隔离重放的 492 份答案逐项一致。生成内容属于不可信输入，只在隔离环境测试。离线复核命令仅读取评分记录。早期 32 题试跑有 13 条生成触及上限，后续补跑只留日志，未计入主表。

## 源码与原始记录

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 真实引擎 GSM8K | EXP26 | [gsm8k_engine](src/gsm8k_engine/) | [EXP26_results.zip](raw/EXP26_results.zip) |
| 代码生成与隔离评分 | HumanEval | [humaneval](src/humaneval/) | [HumanEval_results.zip](raw/HumanEval_results.zip) |
| 三方案数学对照 | EXP09 | [gsm8k_roundtrip](src/gsm8k_roundtrip/) | [EXP09_results.zip](raw/EXP09_results.zip) |
| 三条 INT8 路径 | EXP19 | [gsm8k_fusion](src/gsm8k_fusion/) | [EXP19_results.zip](raw/EXP19_results.zip) |
| 32 题试跑 | EXP06 | 原运行入口缺失 | [EXP06_results.zip](raw/EXP06_results.zip) |

[全部汇总表](data/) · [复核与运行](../../docs/reproduce.md) · [返回首页](../../README.md)
