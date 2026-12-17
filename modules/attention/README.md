# 融合注意力与数值验证

**移除分阶段反量化后，输出与耗时如何变化？**

[最终分块与合并内核](../decode/src/profile/fusion.py) 每块处理 64 个 token，按页表读 INT8，融合反量化、局部 softmax 及加权求和，再用 FP32 合并。28 个查询头共享 4 个 KV 头。输出缓冲复用依赖单流和串行调度。

早期逐元素预检有 5/7 组不完全相同。保留失败入口，后续使用独立 FP32 参考、相对误差、逐元素容差及同路径重放。分阶段与融合路径在该次预检中有 11/57,344 个元素不同。数值容差通过不能保证贪心序列一致。

3,520 × 4 的首段解码注意力含写入时间为分阶段 110.39、融合 91.58、原生 67.04 微秒。相对分阶段省 17.04%，同时仍高于原生。详见[单层计时](../decode/data/EXP28_attention.csv)、[内核采样](../decode/data/EXP28_kernels.csv)与[共享原包](../decode/raw/EXP28_results.zip)。

[融合逐次时间](data/EXP17b_trials.csv) · [固定历史逐位置对照](data/EXP18_positions.csv) · [独立生成得分](../quality/data/gsm8k_fusion.txt)

## 源码与原始记录

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 融合与分阶段对照 | EXP17b | [fused_decode](src/fused_decode/) | [EXP17b_results.zip](raw/EXP17b_results.zip) |
| 固定历史回放 | EXP18 | [logit_replay](src/logit_replay/) | [EXP18_results.zip](raw/EXP18_results.zip) |
| 严格预检失败记录 | EXP17 | [strict_preflight](src/strict_preflight/) | 预检失败，无结果包 |

[全部汇总表](data/) · [复核与运行](../../docs/reproduce.md) · [返回首页](../../README.md)
