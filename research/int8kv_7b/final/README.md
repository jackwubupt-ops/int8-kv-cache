# 静态 INT8 KV Cache 结项材料

[结项报告](INT8_KV_Cache_Final.md) · [融合注意力](src/fusion.py) · [缓存读写](src/kv_ops.py) · [运行时接入](src/bench.py) · [CUDA 事件](src/watch28.py) · [测试协议](src/protocol28.py)

适用于 Qwen2.5-7B-Instruct 单卡 SGLang 离线研究。主张仅限对应负载与实现。EXP24 在指定缓冲预算下对比手动拆批和合批，EXP25 在相同容量下比较同批量，EXP26 验证可缩批的 GSM8K 路径，EXP27 评估等长专用 Compact，EXP28 在相同槽位、相同批量下拆解解码性能并测试检索。独立 HumanEval 通过 Transformers 模拟量化。不同路径的质量指标分开报告。

## 使用 Python 3.10+ 复算

在本目录运行 `python3 verify.py`。仅需标准库，读取下列数据，不执行模型答案。测试会校验随附数据和关键数值，原始生成与模型权重未公开。

- [EXP24–25](data/batching.csv) 保留主负载原始调用秒数。每个方案按输出 token 总量除以总秒数计算吞吐。
- [EXP26](data/gsm8k.csv) 为逐题对错。[EXP27](data/compact.csv) 为原生、Cached 和 Compact 的完整调用时间。
- EXP28 的[完整计时](data/EXP28_trials.csv)按轮次、负载和精度区分。TPOT 来自预填充结束至末次前向结束的 CUDA 事件窗口，完整吞吐来自独立无探针调用。
- [单层诊断](data/EXP28_attention.csv)为第 2 至 7 个解码步的含写入注意力均值。[Kineto](data/EXP28_kernels.csv)为独立第 3 步的选定内核均值。无 Nsight Compute 带宽计数器。
- [合成检索](data/EXP28_retrieval.csv)按 3 个长度、5 个深度各 10 题对照。[HumanEval](data/HumanEval_scores.csv)按原题 ID 列出三组状态。完整函数抽取后在隔离进程内评分，所有失败留在分母中。未使用外部代码榜单的结果。

## EXP28 研究入口

src 为最后一轮执行逻辑，去除了机器相关的默认模型和校准目录。原始融合内核和 KV 读写代码保持不变。使用历史 EXP12 环境布局，需本地 SGLang 0.5.4.post3、PyTorch 2.8、Triton 3.4.0、CUDA 12.8、模型和与计划哈希一致的 EXP05 校准文件。检查命令会拒绝缺失的依赖或不一致的校准。下列命令从本目录构建，再从已有实验工作目录启动。

```bash
python3 -m zipapp src -o exp28_7b.zip
APP="$(pwd)/exp28_7b.zip"
cd "$WORKDIR"
./venv-int8kv/bin/python "$APP" --source "$SCALE_DIR" --model "$MODEL_DIR" --check
```

WORKDIR 下需有 exp12_sgl/runtime/venv 和 CUDA 工具链。SCALE_DIR 包含 scales_64.pt。通过检查后去掉 --check 才会启动后台任务。该入口仅包含 EXP28 固定形状运行和检索，不能直接复现早期各轮的不同调度，也不作为线上服务插件。
