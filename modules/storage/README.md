# 分页存储与缓存读写

**INT8 数据是否真的存进了正确的槽位？**

先验证分页存储，再按相同输入对比 SGLang 两条读写路径。分页测试中的 BF16 参考也经过相同的 INT8 往返，用于验证索引、写入和还原。896 次摘要无差异、768 个解码位置一致，不能由此推断原生 BF16 和 INT8 等效。

接入 SGLang 后，2,049 行池的 KV 数据张量从 112.055 降至 56.027 MiB，两条诊断路径各核对 1,792 次写入和 3,584 次读取。后续按联合读写、有效槽位索引、工作区复用分别对照。

[最终读写内核](../decode/src/profile/kv_ops.py) · [正反序对照](data/EXP14_order_comparison.csv) · [有效索引计时](data/EXP15_metrics.csv) · [缓冲复用](data/EXP16_trials.csv) · [容量对照](../capacity/)

## 源码与原始记录

| 验证项 | 运行编号 | 源码 | 数据 |
|---|---|---|---|
| 分页槽位校验 | EXP11 | [paged_pool](src/paged_pool/) | [EXP11_results.zip](raw/EXP11_results.zip) |
| 接入 SGLang | EXP12 | [sglang_adapter](src/sglang_adapter/) | [EXP12 明文记录](raw/sglang_adapter/) |
| Triton 正反序读写 | EXP14 | [triton_io](src/triton_io/) | [EXP14 明文记录](raw/triton_io/) · [EXP14_reverse_results.zip](raw/EXP14_reverse_results.zip) |
| 有效槽位读取 | EXP15 | [indexed_read](src/indexed_read/) | [EXP15 明文记录](raw/indexed_read/) |
| 联合读取与缓冲复用 | EXP16 | [buffer_reuse](src/buffer_reuse/) | [EXP16 明文记录](raw/buffer_reuse/) |

[全部汇总表](data/) · [复核与运行](../../docs/reproduce.md) · [返回首页](../../README.md)
