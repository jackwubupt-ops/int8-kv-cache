# 源码与原始结果索引

[项目首页](../README.md) · [运行方法](reproduce.md) · [SHA-256 清单](../SHA256SUMS.txt) · [原始程序打包参数](../tools/snapshots.json)

按验证问题定位。公开包移除了运行环境、机器路径与进程标识，保留测量、公开测试题和模型回答。详见[数据清理与双哈希校验](publication.md)。不要直接执行生成内容。

## [容量与合批](../modules/capacity/)

[本模块汇总表](../modules/capacity/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 固定预算手动合批 | EXP24 | [budget](../modules/capacity/src/budget/) | [EXP24_results.zip](../modules/capacity/raw/EXP24_results.zip) |
| 相同槽位与批量 | EXP25 | [equal_batch](../modules/capacity/src/equal_batch/) | [EXP25_results.zip](../modules/capacity/raw/EXP25_results.zip) |

## [解码性能与内核归因](../modules/decode/)

[本模块汇总表](../modules/decode/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 最终解码计时与检索 | EXP28 | [profile](../modules/decode/src/profile/) | [EXP28_results.zip](../modules/decode/raw/EXP28_results.zip) |
| 等长 Compact 网格 | EXP27 | [compact_grid](../modules/decode/src/compact_grid/) | [EXP27_results.zip](../modules/decode/raw/EXP27_results.zip) |
| 缓存调度交叉复测 | EXP22 | [dispatch_crossover](../modules/decode/src/dispatch_crossover/) | [EXP22 明文记录](../modules/decode/raw/dispatch_crossover/) |
| 长短上下文扫描 | EXP23 | [length_sweep](../modules/decode/src/length_sweep/) | [EXP23 明文记录](../modules/decode/raw/length_sweep/) · [EXP23_trials.csv](../modules/decode/raw/EXP23_trials.csv) |
| 启动与输出复用 | EXP21 | [dispatch_reuse](../modules/decode/src/dispatch_reuse/) | [EXP21_results.zip](../modules/decode/raw/EXP21_results.zip) |
| 融合对原生基准 | EXP20 | [native_baseline](../modules/decode/src/native_baseline/) | [EXP20_results.zip](../modules/decode/raw/EXP20_results.zip) |
| 还原路径基线 | EXP13 | [offline_baseline](../modules/decode/src/offline_baseline/) | [EXP13_results.zip](../modules/decode/raw/EXP13_results.zip) |

## [任务质量与长上下文](../modules/quality/)

[本模块汇总表](../modules/quality/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 真实引擎 GSM8K | EXP26 | [gsm8k_engine](../modules/quality/src/gsm8k_engine/) | [EXP26_results.zip](../modules/quality/raw/EXP26_results.zip) |
| 代码生成与隔离评分 | HumanEval | [humaneval](../modules/quality/src/humaneval/) | [HumanEval_results.zip](../modules/quality/raw/HumanEval_results.zip) |
| 三方案数学对照 | EXP09 | [gsm8k_roundtrip](../modules/quality/src/gsm8k_roundtrip/) | [EXP09_results.zip](../modules/quality/raw/EXP09_results.zip) |
| 三条 INT8 路径 | EXP19 | [gsm8k_fusion](../modules/quality/src/gsm8k_fusion/) | [EXP19_results.zip](../modules/quality/raw/EXP19_results.zip) |
| 32 题试跑 | EXP06 | 原运行入口缺失 | [EXP06_results.zip](../modules/quality/raw/EXP06_results.zip) |

## [融合注意力与数值验证](../modules/attention/)

[本模块汇总表](../modules/attention/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 融合与分阶段对照 | EXP17b | [fused_decode](../modules/attention/src/fused_decode/) | [EXP17b_results.zip](../modules/attention/raw/EXP17b_results.zip) |
| 固定历史回放 | EXP18 | [logit_replay](../modules/attention/src/logit_replay/) | [EXP18_results.zip](../modules/attention/raw/EXP18_results.zip) |
| 严格预检失败记录 | EXP17 | [strict_preflight](../modules/attention/src/strict_preflight/) | 预检失败，无结果包 |

## [分页存储与缓存读写](../modules/storage/)

[本模块汇总表](../modules/storage/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 分页槽位校验 | EXP11 | [paged_pool](../modules/storage/src/paged_pool/) | [EXP11_results.zip](../modules/storage/raw/EXP11_results.zip) |
| 接入 SGLang | EXP12 | [sglang_adapter](../modules/storage/src/sglang_adapter/) | [EXP12 明文记录](../modules/storage/raw/sglang_adapter/) |
| Triton 正反序读写 | EXP14 | [triton_io](../modules/storage/src/triton_io/) | [EXP14 明文记录](../modules/storage/raw/triton_io/) · [EXP14_reverse_results.zip](../modules/storage/raw/EXP14_reverse_results.zip) |
| 有效槽位读取 | EXP15 | [indexed_read](../modules/storage/src/indexed_read/) | [EXP15 明文记录](../modules/storage/raw/indexed_read/) |
| 联合读取与缓冲复用 | EXP16 | [buffer_reuse](../modules/storage/src/buffer_reuse/) | [EXP16 明文记录](../modules/storage/raw/buffer_reuse/) |

## [量化粒度与算子误差](../modules/quantization/)

[本模块汇总表](../modules/quantization/data/)

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 固定前缀分布 | EXP08 | [distribution](../modules/quantization/src/distribution/) | [EXP08_results.zip](../modules/quantization/raw/EXP08_results.zip) |
| 量化范围消融 | EXP10 | [operator_ab](../modules/quantization/src/operator_ab/) | [EXP10 明文记录](../modules/quantization/raw/operator_ab/) |
| 64 样本校准 | EXP05 | 原运行入口缺失 | [EXP05 明文记录](../modules/quantization/raw/calibration/) |

## 覆盖与缺口

- 25 组公开结果（17 个 ZIP、8 个明文目录）、23 组可重建的公开程序。EXP14 的执行与反序复测共享同一份源码。EXP28 的检索和解码证据共享同一个原包。
- EXP23 公开每轮、负载、臂、输出量及正式计时，移除运行环境信息，并保留可复算的测量与输出。私有原包 SHA-256 为 `0f2ca36d5a4e87851af48ab13de0005a617af61c86813d4c78995897e480ea83`。
- EXP05、06 有原始结果，未找到当时的启动包。EXP01–04 与 EXP07 缺少原始结果包。EXP17 有失败预检源码，无诊断包。未用汇总反推或补造原始记录。
- EXP21–23 保留 REVIEW。EXP28 为 SUCCESS / PASS_WITH_NOTES，缺少 ncu。静态逐通道校准张量、模型权重、运行环境不在仓库内。
