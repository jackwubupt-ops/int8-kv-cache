# INT8 KV Cache · Qwen2.5-7B-Instruct

[中文阶段报告](docs/STAGE_REPORT.zh-CN.md) · [七页 PDF](docs/INT8_KV_Cache_Stage_Report.pdf) · [六组负载](results/EXP20_profiles.csv) · [96 次计时](results/EXP20_trials.csv) · [EXP21 操作说明](src/exp21/README.md)

本目录可独立放入原项目。未改动原项目入口。实验使用单张 RTX 4090、SGLang 0.5.4.post3、PyTorch 2.8.0、Triton 3.4.0 与 CUDA 12.8。这里只支持离线研究配置。

## 结项结论 · EXP28 与 HumanEval

[最终报告](final/INT8_KV_Cache_Final.md) · [融合内核与数据复核](final/)

约 448 MiB 缓冲预算下，4 条 3,520 token 请求由两批合为一批，离线吞吐提高 42.25%。同批量主测 3,072 × 4、输出 512 时，每步耗时增加 2.66%。256 道 GSM8K 样本同分，8,064 token 合成检索下降 16 个百分点。长上下文精确检索优先用 BF16。以下内容保留早期实验当时的结论。

## EXP20 阶段记录

EXP20 已完成，状态为 REVIEW。固定 8,192 个逻辑槽位，KV 张量由 448.055 MiB 变为 224.027 MiB。另行采样得到工作进程显存最大值降低 238–260 MiB。固定测试组合每条路径输出 7,680 个 token，合计吞吐由 120.61 降至 119.61 token/s。只有 1,920 × 1 在两种顺序下均快于原生。128 × 1 存在顺序敏感性。Staged 和 Fused 注意力在诊断容差内存在逐元素差异。

EXP19 在相同题目上对比了三条 INT8 路径。Fused 答对 121/128，Pair_buf 答对 122/128。尚缺同批题目下原生 BF16 对 Fused 的质量比较。未测线上服务吞吐和并发容量。

## 离线复核与重建

进入本目录，用 Python 3.10 或以上版本执行。以下命令只需要标准库。

```bash
python -B -m unittest discover -s tests -v
python -B tools/audit20.py
python -B tools/build.py all
```

持有原始结果包时，可以直接核验每次调用的形状、时间、输出一致性、内存和汇总值。命令只读取压缩包里的数据。

```bash
python -B tools/audit20.py --archive /path/to/EXP20_results.zip --out dist/recomputed
```

- results/evidence.json 收录可用原始结果包的 SHA-256 和摘要。早期缺包及失败尝试在报告中注明。
- 每个引擎对每个负载的显存测量来自单独一次调用。CSV 中同一引擎同一负载的四行共享该测量，合计 24 次。按引擎和负载去重后再做显存统计。
- src 下保留 EXP08 至 EXP21 共 15 个源码快照，包括失败的 EXP17 与后续 EXP17b。各版本有独立的运行前提，构建全部快照不会依次运行实验。EXP12 含环境安装流程。
- results/source_hashes.json 记录源码与当时的压缩包摘要。重建时按源码字节校验，压缩时间与压缩算法可能导致 ZIP 摘要不同。主动编辑源码后可用 --modified 构建。
- 不含模型、校准权重、问答全文和完整原始结果包。早期实验需另备原项目与相应数据。

## EXP21 待验证

保持 EXP20 Fused 内核不变，复用分层输出、缓存 Triton 启动函数并减少网格计算。候选方案仅供单流、固定批量、无重叠调度测试。单元测试使用模拟数据，实际正确性和速度需要 GPU 验证。

用 `python tools/build.py exp21` 构建，再将 dist/exp21_7b.zip 放到原 AutoDL 数据盘。以下命令依赖现有 EXP12 环境、本地 7B 模型和 EXP05 的 scales_64.pt，不重装依赖。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp21_7b.zip --check && ./venv-int8kv/bin/python exp21_7b.zip
./venv-int8kv/bin/python exp21_7b.zip --status
```

校准文件摘要与依赖版本见 [实验配置](src/exp21/base.json)。快速检查使用 --quick，正式测试不带该参数。候选版通过同引擎对照后，仍须独立进程与原生 BF16 复测。
