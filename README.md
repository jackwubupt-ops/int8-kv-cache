# INT8 KV Cache for SGLang

在 RTX 4090 上为 Qwen2.5-7B-Instruct 实现静态逐通道 INT8 KV 缓存，用 Triton 在解码注意力中按需反量化。这里验证两个问题。压缩 KV 后，同样的缓存预算能否装下更多请求？如果 BF16 已能一次装下所有请求，INT8 还能带来什么收益？

**在约 448 MiB 的指定缓冲预算内，4 条长请求由两批合为一批，离线输出吞吐提高 42.25%。双方都能合批时，同一负载的 INT8 吞吐低 1.87%。** 对接近 8K 的精确检索，建议优先使用 BF16。

[结项报告 PDF](docs/INT8_KV_Cache_Final.pdf) · [在线阅读](docs/report.md) · [源码与原始结果索引](docs/evidence.md) · [复核与运行](docs/reproduce.md) · [Phase 1 对照分支](https://github.com/jackwubupt-ops/int8-kv-cache/tree/phase-1)

## 按验证问题阅读

| 验证模块 | 核心问题与结论 | 直接查看 |
|---|---|---|
| [容量与合批](modules/capacity/) | 同容量 KV 数据张量减少 50%。在指定预算下，预设逻辑槽位从 8,192 增至 14,848 | [预算实验](modules/capacity/src/budget/) · [对照数据](modules/capacity/data/batching.csv) |
| [解码性能](modules/decode/) | 同批量长输出主测中，每步耗时增加 2.66%。四组单请求负载每步耗时均下降 | [事件计时](modules/decode/src/profile/watch28.py) · [逐轮时间](modules/decode/data/EXP28_trials.csv) |
| [任务质量与长文检索](modules/quality/) | GSM8K 样本同分。8,064 token 合成检索下降 16 个百分点 | [真实引擎](modules/quality/src/gsm8k_engine/) · [代码题](modules/quality/src/humaneval/) · [检索](modules/quality/data/EXP28_retrieval.csv) |
| [融合注意力](modules/attention/) | 解码时边读边反量化，减少分阶段还原的开销。原生分块内核在两组采样中仍更快 | [融合内核](modules/decode/src/profile/fusion.py) · [内核采样](modules/decode/data/EXP28_kernels.csv) |
| [分页存储与读写](modules/storage/) | 校验槽位映射、INT8 读写、有效索引和输出缓冲复用 | [读写内核](modules/decode/src/profile/kv_ops.py) · [分页校验](modules/storage/data/paged_pool.txt) |
| [量化选型](modules/quantization/) | 在固定 BF16 历史下，静态逐通道相对动态逐头的平均 KL 降低约 74.9% | [量化路径](modules/quantization/src/distribution/) · [分布对照](modules/quantization/data/distribution.txt) |

每个模块把运行源码放在 `src/`，汇总和分析表放在 `data/`，原始结果放在 `raw/`。25 组结果均已移除主机环境记录，保留逐次测量和得分。[清理与校验说明](docs/publication.md)列出了原包与公开包的 SHA-256。同一次运行产生的多类证据只保存一份，其他模块直接链接到对应文件。原实验编号用于追溯运行版本。

## 压缩收益取决于批量如何变化

| 对照条件 | 原生 BF16 | 静态 INT8 Cached | 变化 |
|---|---:|---:|---:|
| 固定 14,848 槽位，KV 数据张量 | 812.055 MiB | 406.027 MiB | −50.00% |
| 固定 14,848 槽位，计入列出的缓冲 | 812.055 MiB | 443.123 MiB | −45.43% |
| 约 448 MiB 缓冲预算，逻辑槽位 | 8,192 | 14,848 | +81.25% |
| 预算受限，3,520 × 4，输出 64 | 71.86 tok/s，分两批 | 102.21 tok/s，一批 | +42.25% |
| 双方一次合批，3,520 × 4，输出 64 | 104.16 tok/s | 102.21 tok/s | −1.87% |
| 双方一次合批，3,072 × 4，输出 512 | 18.391 ms/步 | 18.880 ms/步 | +2.66% |

预算包含列明的 KV、步长、工作区、临时区及输出缓冲，不含模型权重、激活与分配器。容量和批次由实验预设。离线吞吐按输出 token 总量除以完整调用总时间计算。最后一行单独测量预填充结束后的 CUDA 流间隔。所有变化都以 BF16 为基准。

## 质量证据分两条路径

**SGLang 真实存储**使用原生 BF16 和 INT8 Cached 独立生成。GSM8K 256 题双方各答对 233 题，其中各有 3 题仅本方答对。合成档案检索在 512 和 4,096 token 上分别同为 50/50、48/50。在 8,064 token 上，BF16 为 50/50，INT8 为 42/50，8 次失分均输出了格式正确但数值错误的访问码。

**Transformers 数值模拟**在 K、V 写入 BF16 缓存前执行量化再还原。三列使用相同题目和独立贪心生成。

| 任务 | BF16 | 动态逐头 TH_A | 静态逐通道 CH_A |
|---|---:|---:|---:|
| GSM8K · 128 题 | 114（89.06%） | 112（87.50%） | 115（89.84%） |
| HumanEval · 全部 164 题，聊天提示 Pass@1 | 133（81.10%） | 134（81.71%） | 132（80.49%） |

静态实现未做全量 1,319 题 GSM8K。HumanEval 仅验证量化数值路径。以上结果不能证明精度等效或在线服务提速。

## 从源码到结果

主实现使用 28 层、4 个 KV 头、128 维通道的固定 K/V 步长。写入时转换为有符号 INT8。解码时按物理槽位索引分块读取，每块 64 token，在 Triton 内反量化并用 FP32 归约。Cached 复用启动函数和逐层输出缓冲。保留原生 BF16 对照及 Compact 等长网格的负结果。

在仓库根目录使用 Python 3.10+ 即可离线复核，无需 GPU 或安装依赖。

```bash
python3 tools/verify.py
```

GPU 实验限定为 SGLang 0.5.4.post3、PyTorch 2.8.0、Triton 3.4.0、CUDA 12.8 的单卡离线配置，关闭 CUDA Graph、重叠调度及前缀缓存。Kineto 已采集，缺少 Nsight Compute 硬件计数器，未测得显存带宽利用率。请先阅读[运行条件及数据边界](docs/reproduce.md)。

## 历史对照

[Phase 1](https://github.com/jackwubupt-ops/int8-kv-cache/tree/phase-1) 保留动态逐头服务实现、补丁、原始结果和测试，作为交叉验证与后续实验设计的对照。两条路线的设备、引擎版本和负载不同，详见[如何做交叉验证](docs/cross-validation.md)。
