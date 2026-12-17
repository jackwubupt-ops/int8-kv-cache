# 解码性能与内核归因

**KV 变小之后，哪些负载实际变快？**

主测为输入 3,072、批量 4、每条输出 512。BF16 每步 18.391 ms，Cached 每步 18.880 ms，四轮均变慢。单请求的四组长输出负载每步耗时下降 1.02% 至 1.73%。

| 测量层级 | 统计口径 | 证据 |
|---|---|---|
| 整次调用 | 无插桩运行，按输出量除以总时间 | [80 次调用](data/EXP28_trials.csv) |
| 解码窗口 | 同一 CUDA 流上，末次和首次前向结束之差除以输出长度减一 | [事件与控制逻辑](src/profile/watch28.py) |
| 含写入的注意力 | 独立 8 token 调用，取第 2 至 7 个解码步，28 层均值 | [分路径数据](data/EXP28_attention.csv) |
| GPU 内核 | Kineto 独立采集第 3 个解码步，每项 28 次调用 | [单内核采样](data/EXP28_kernels.csv) |
| 等长网格裁剪 | 同一引擎交替计时 | [48 对比较](data/EXP27_pairs.csv) |

3,520 × 4 上，融合版分块内核均值为 57.45 微秒，原生第一阶段为 33.53 微秒。无 Nsight Compute 硬件计数器，无法据此确定带宽、占用率或寄存器压力。完整调用和事件窗口分开计时，差值包含噪声。

[最终实现](src/profile/) 同时支持[检索协议](src/profile/protocol28.py)。检索结果按任务归入[质量模块](../quality/)。早期长短负载扫描保留全部 160 条正式计时，另附[可审阅的逐层结果](raw/length_sweep/)和[逐次计时](raw/EXP23_trials.csv)。原始 REVIEW 的结论继续标为探索性。

## 源码与原始记录

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 最终解码计时与检索 | EXP28 | [profile](src/profile/) | [EXP28_results.zip](raw/EXP28_results.zip) |
| 等长 Compact 网格 | EXP27 | [compact_grid](src/compact_grid/) | [EXP27_results.zip](raw/EXP27_results.zip) |
| 缓存调度交叉复测 | EXP22 | [dispatch_crossover](src/dispatch_crossover/) | [EXP22 明文记录](raw/dispatch_crossover/) |
| 长短上下文扫描 | EXP23 | [length_sweep](src/length_sweep/) | [EXP23 明文记录](raw/length_sweep/) · [EXP23_trials.csv](raw/EXP23_trials.csv) |
| 启动与输出复用 | EXP21 | [dispatch_reuse](src/dispatch_reuse/) | [EXP21_results.zip](raw/EXP21_results.zip) |
| 融合对原生基准 | EXP20 | [native_baseline](src/native_baseline/) | [EXP20_results.zip](raw/EXP20_results.zip) |
| 还原路径基线 | EXP13 | [offline_baseline](src/offline_baseline/) | [EXP13_results.zip](raw/EXP13_results.zip) |

[全部汇总表](data/) · [复核与运行](../../docs/reproduce.md) · [返回首页](../../README.md)
