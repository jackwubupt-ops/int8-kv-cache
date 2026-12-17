# INT8 KV Cache for SGLang

在 Qwen2.5-7B-Instruct 上，我先用动态逐头量化提高长请求吞吐。全量 GSM8K 准确率下降了 1.14 个百分点，促使我重新评估量化粒度，并将静态逐通道方案接入 SGLang。

[服务压测报告](docs/stage4-report.md) · [量化对照与内核设计](research/int8kv_7b/docs/STAGE_REPORT.zh-CN.md) · [代码与复现](#reproduce)

## Phase 1 · 动态逐头量化与长请求吞吐

**目标是让同一张 GPU 同时容纳更多请求。** 在 RTX 4090 D 上使用 SGLang v0.5.12 和 Triton 后端，将静态显存比例固定为 0.85。K、V 以 INT8 存储，每个 token 的每个 KV 头分别保存一个 BF16 步长。Triton 在写入时融合量化，在 Decode 和 Extend 内核中按需反量化，避免整层还原 BF16 缓存。

| 服务压测与内核测试 | BF16 | 动态 INT8 |
|---|---:|---:|
| KV 容量（token） | 99,750 | 196,433（1.97×） |
| 128 个长请求的峰值同时运行数 | 11 | 23 |
| 128 个长请求的输出吞吐（token/s） | 251.8 | 323.1（+28.3%） |
| 解码注意力耗时，批量 32、上下文 32,768 | 2.377 ms | 1.380 ms |
| GSM8K 全部 1,319 题准确率 | 90.30% | 89.16% |

长请求一次性提交，每条输入 8,192、输出 512 token。另三组服务负载的输出吞吐提升 21.4% 至 23.1%。[完整压测结果](docs/stage4-report.md)还记录了首 token 延迟、逐 token 延迟和不同后端的精度对照。

### 为什么改变量化粒度

动态融合版的 GSM8K 准确率下降 **1.14 个百分点**（McNemar p = 0.020），未达到预设精度目标。分析 K 的通道分布时，我发现同一头内各通道的幅值差异很大。若多个通道共用一个步长，少数大幅值通道可能让小幅值通道的量化过粗。为检验这个假设，我固定生成历史，单独比较每一步的预测分布。

<a id="phase-2"></a>
## Phase 2 · 静态逐通道量化与融合解码

### 先比较预测分布

在 16 条输入的 768 个解码位置上，各方案使用相同的 BF16 历史。KL 散度按 `KL(BF16 || 量化方案)` 计算，数值越小表示预测分布越接近基线。

| 方案 | 平均 KL 散度（nat） | 与 BF16 的 Top-1 一致率 |
|---|---:|---:|
| 动态逐头 | 0.004415 | 98.307% |
| 静态逐通道 | **0.001109** | **99.089%** |
| 混合粒度 | 0.001059 | 98.307% |

静态逐通道相较动态逐头的平均 KL 散度**降低约 74.9%**。混合方案的平均 KL 略低，但与静态逐通道的差值置信区间跨零。考虑到静态步长能简化缓存读写，后续实现采用按层、KV 头和通道预先校准的固定步长。

**精度验证仍在进行。** 固定历史下的分布更接近 BF16，尚不能证明独立生成时的任务准确率已恢复。静态方案仍需与原生 BF16 在相同条件下完成全量 GSM8K 对照。

### 再验证固定容量下的开销

在 RTX 4090 上使用 SGLang 0.5.4.post3。解码内核直接读取 INT8 KV，分块反量化并用 FP32 归约。预填充仍沿用 BF16 还原路径。优化版复用每层输出缓冲区并缓存 Triton 启动函数。

固定 8,192 个逻辑槽位后，**KV 数据张量从 448.055 MiB 降至 224.027 MiB**。这里仅统计 K 与 V 数据，不含模型权重、步长和工作区。

| 输入 token × 批量 | 原生 BF16 | 融合 INT8 | 融合 INT8 + 缓冲复用 |
|---|---:|---:|---:|
| 128 × 1 | 58.678 | 58.586 | 58.523 |
| 1,024 × 1 | 54.648 | 54.870 | 55.073 |
| 1,920 × 1 | 50.552 | 51.001 | 51.037 |
| 128 × 4 | 222.477 | 220.230 | 221.528 |
| 1,024 × 4 | 173.103 | 171.581 | 171.654 |
| 1,920 × 4 | 141.403 | 138.366 | 138.574 |
| **综合吞吐（token/s）** | **120.484** | **119.727** | **119.939** |

四轮交替复测共 384 次正式调用，每条请求输出 64 个 token。综合吞吐按各路径总输出 token 数除以总耗时计算，计入预填充和解码。复用缓冲的版本较原生 BF16 **低 0.45%**，较直接融合版高 0.18%。各轮变化方向有波动，不能据此认定缓冲复用能稳定加速。

Phase 1 让调度器使用节省出的显存接纳更多请求。Phase 2 固定容量和批量，考察压缩缓存本身的开销。硬件和软件版本也不同，两个百分比不能直接比较。

<a id="reproduce"></a>
## 代码与复现

- **Phase 1**　[SGLang 补丁](sglang_patch/) · [安装与运行脚本](scripts/stage4/) · [服务评测源码](experiments/stage4/) · [结果](results/) · [实现决策](docs/stage4-decision-log.md) · [工程记录](docs/stage4-engineering-draft.md)。应用补丁后启用 `--kv-cache-dtype int8_per_token_head --attention-backend triton`。
- **Phase 2**　[实验目录与运行说明](research/int8kv_7b/README.md) · [内核源码](research/int8kv_7b/src/) · [早期离线报告 PDF](research/int8kv_7b/docs/INT8_KV_Cache_Stage_Report.pdf) · [历史结果与校验值](research/int8kv_7b/results/evidence.json)。历史报告中的两轮数据对应早期实现，本页表格采用后续四轮复测汇总。
- **参考实现**　[PyTorch 原型](int8kv/) · [误差分析](docs/stage0-3-report.md) · [框架调研](docs/stage0-framework-survey.md) · [服务器手册](docs/server-runbook.md) · [校准](experiments/stage5_calibrate.py) · [算子](experiments/stage5_operator.py) · [模型评测](experiments/stage5_eval.py) · [AutoDL 脚本](scripts/stage5/run_autodl.sh)。

两个引擎版本请使用独立环境。GPU 复测需要本地模型与对应校准文件，仓库不分发模型权重或校准张量。

### 本地测试

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

仅检查离线实验的数据与控制逻辑时，可在仓库根目录使用 Python 3.10 或更高版本运行以下命令，无需 GPU。

```bash
python3 -B -m unittest discover -s research/int8kv_7b/tests -v
```
