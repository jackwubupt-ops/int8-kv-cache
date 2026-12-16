# INT8 KV Cache for SGLang

在 Qwen2.5 上研究如何用 INT8 存储注意力的 Key 和 Value，并在读取时融合反量化。仓库包含 PyTorch 参考实现、SGLang 补丁、Triton 内核和配对评测。

[服务压测报告](docs/stage4-report.md) · [7B 离线实验报告](research/int8kv_7b/docs/STAGE_REPORT.zh-CN.md) · [PDF](research/int8kv_7b/docs/INT8_KV_Cache_Stage_Report.pdf) · [数据与复现](research/int8kv_7b/README.md)

## 两条实验路线

| | 阶段 4 · 动态逐头量化 | 7B 实验 · 静态逐通道量化 |
|---|---|---|
| 研究问题 | 固定显存预算，能容纳多少请求、提高多少服务吞吐？ | 固定 KV 槽位数，能节省多少显存、付出多少吞吐成本？ |
| 量化方式 | 每个 token 的每个 KV 头单独计算步长 | 从校准集确定每层、每个 KV 头和通道的步长 |
| 实现 | SGLang v0.5.12 补丁，融合写入、decode 和 extend | SGLang 0.5.4.post3 独立实验环境，decode 直接读取 INT8，预填充保留还原路径 |
| 设备 | RTX 4090 D | RTX 4090 |
| 主要结果 | KV 容量达到 BF16 的 **1.969 倍** | KV 数据张量减少 **50%**，固定负载组合吞吐下降 **0.83%** |

两组实验使用 Qwen2.5-7B-Instruct。服务压测允许调度器利用新增容量，离线测试固定批量为 1 或 4。硬件、软件栈与负载也有差异，不能用两组吞吐增幅给量化方式排名。

## 在本机复核 EXP20

从仓库根目录执行，使用 Python 3.10 或更高版本。以下命令只依赖标准库，无需 GPU、模型或网络。

```bash
python3 research/int8kv_7b/tools/audit20.py
python3 -B -m unittest discover -s research/int8kv_7b/tests -v
python3 research/int8kv_7b/tools/build.py exp21
```

第一条命令从 [96 次计时](research/int8kv_7b/results/EXP20_trials.csv) 重算[六组负载](research/int8kv_7b/results/EXP20_profiles.csv)。第二条检查数据和实验控制逻辑。第三条生成 `research/int8kv_7b/dist/exp21_7b.zip`，不会启动 GPU 实验。

## 静态逐通道量化 · EXP18–21

EXP20 固定 8,192 个逻辑槽位，每条请求输出 64 个 token。原生 BF16 和 Fused INT8 各启动两次，第二轮交换引擎和负载顺序。

| EXP20 指标 | 原生 BF16 | Fused INT8 | 变化 |
|---|---:|---:|---:|
| KV 数据张量 | 448.055 MiB | 224.027 MiB | −50.00% |
| 固定测试组合吞吐 | 120.61 token/s | 119.61 token/s | −0.83% |
| 输入 1,920 token、批量 1 | 50.71 token/s | 51.47 token/s | +1.50% |

- **显存**　计入步长、工作区和验证缓冲后，列出的分配项合计节省 206.111 MiB。另用 NVML 对 24 次独立调用采样，工作进程显存采样最大值降低 238–260 MiB，约 1.4%–1.7%。采样不保证捕获瞬时峰值。
- **速度**　组合吞吐按每条路径生成的 7,680 个 token 除以总耗时计算，包含预填充和解码。只有 1,920 × 1 在两种执行顺序下均更快。128 × 1 的排名随顺序变化，且 Staged 和 Fused 注意力有容差内的逐元素差异，实验状态保留为 `REVIEW`。
- **质量**　EXP18 固定历史下 Fused 与 Pair_buf 在 637/640 个位置选词一致。EXP19 独立生成时，两者分别答对 121/128 和 122/128 道 GSM8K 题。两者均存储 INT8 KV，尚缺同批题目上的原生 BF16 对照。
- **下一步**　[EXP21](research/int8kv_7b/src/exp21/README.md) 复用分层输出缓冲并缓存 Triton 启动函数。已完成离线测试，GPU 正确性与性能待验证。

GPU 复测需本地模型、EXP05 校准文件和 EXP12 独立环境。详见 [EXP20 运行说明](research/int8kv_7b/src/exp20/README.md) 和 [7B 实验目录](research/int8kv_7b/README.md)。本仓库不随附模型权重与校准张量。

## 动态逐头量化 · 阶段 4

K、V 分别存为 INT8，每个 token、每个 KV 头保存 BF16 步长。应用 [SGLang 补丁](sglang_patch/) 后，使用 `--kv-cache-dtype int8_per_token_head --attention-backend triton`。以下数据来自同一阶段的 BF16 Triton 与 INT8 融合版，静态显存比例为 0.85。

| 阶段 4 指标 | BF16 | INT8 融合版 |
|---|---:|---:|
| KV 容量（token） | 99,750 | 196,433 |
| 128 条 8,192 + 512 请求的峰值同时运行数 | 11 | 23 |
| 服务输出吞吐，1,024 × 256（token/s） | 1,285.6 | 1,575.2（+22.5%） |
| 服务输出吞吐，4,096 × 512（token/s） | 502.3 | 618.5（+23.1%） |
| 服务输出吞吐，8,192 × 512（token/s） | 252.7 | 306.9（+21.4%） |
| 解码注意力，批量 32、上下文 32,768 | 2.377 ms | 1.380 ms |
| Needle 检索，约 3,300 / 13,000 token，各 100 题 | 95 / 95 | 96 / 96 |
| GSM8K 全部 1,319 题 | 90.30% | 89.16% |

GSM8K 准确率下降 1.14 个百分点（McNemar p = 0.020），融合版未达到该阶段预设的精度标准。后端敏感性见[阶段 4 报告](docs/stage4-report.md)第 5.3 节。第 7 节记录了这一模型和环境中 FP8 KV 的异常表现及 K 离群通道分析。

### 在独立 GPU 环境复现阶段 4

以下脚本安装阶段 4 的依赖和补丁。请与 EXP12 的离线环境分开使用，先跑小规模检查。

```bash
bash scripts/stage4/setup.sh
RUN_ALL_SMOKE=1 bash scripts/stage4/run_all.sh
nohup bash scripts/stage4/run_all.sh > run_all.log 2>&1 < /dev/null &
```

## 代码与历史记录

| 入口 | 内容 |
|---|---|
| [int8kv](int8kv/) · [阶段 0–3](docs/stage0-3-report.md) | PyTorch 参考实现、KV 分布、算子与模型级误差 |
| [阶段 4 实验](experiments/stage4/) · [结果](results/) | 服务评测、内核微基准、FP8 探针与报告生成 |
| [决策记录](docs/stage4-decision-log.md) · [工程底稿](docs/stage4-engineering-draft.md) | 实现取舍、环境设置和原始测量 |
| [阶段 5 脚本](scripts/stage5/run_autodl.sh) | 原有 AutoDL 流程，含[校准](experiments/stage5_calibrate.py)、[算子](experiments/stage5_operator.py)与[模型评测](experiments/stage5_eval.py) |
| [7B 实验源码](research/int8kv_7b/src/) · [摘要与校验值](research/int8kv_7b/results/evidence.json) | EXP08–21 的 15 个快照，保留 EXP17 预检失败版本和 EXP17b 诊断版 |
| [框架调研](docs/stage0-framework-survey.md) · [服务器手册](docs/server-runbook.md) | 早期调研与原型环境准备 |

主项目使用 [pyproject.toml](pyproject.toml) 中的依赖，pytest 默认收集 `tests/` 和 `tests_stage4/`。7B 离线测试使用上方独立的 unittest 命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```
