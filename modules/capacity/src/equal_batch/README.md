# EXP25 · 同容量对照与固定历史回放

EXP24 用相近的缓冲预算比较了原生 BF16 分两批和 INT8 合批。本轮将两者都设为 14,848 个逻辑槽位，以相同请求和批量直接比较。BF16 的 KV 张量约 812.05 MiB，INT8 的 KV 张量约 406.03 MiB。两条路径的显存预算不同。

## 原 GPU 环境

将本包放到 $WORKDIR。保留本地 Qwen2.5-7B-Instruct、EXP05 校准权重和 EXP12 独立环境。实验包内已含必要的 EXP24 回放 token，不必上传旧结果。无需额外安装。GPU 应无其他任务。

```bash
cd "$WORKDIR"
python3 exp25_7b.zip --check && python3 exp25_7b.zip
python3 exp25_7b.zip --status
tail -f "$(cat exp25_sgl/latest)/exp25.log"
```

默认后台启动。--check 只做文件、校准和配置检查。--quick 仅作短测，不能给出正式速度或完整分歧信息。

## 协议

1. 正式测试使用 4 轮交叉顺序、8 次独立引擎启动、96 次计时调用。两条路径分别测 3,520 × 4 和 7,040 × 2 的分批与合批。首要指标为 3,520 × 4 合批时 INT8 对合批 BF16 的吞吐差。每请求强制生成 64 个 token，按总输出量除以总耗时，不包含预热、检查和固定历史回放。该指标包含预填充、解码及进程通信。不能据此声称纯内核加速、吞吐上限或线上收益。
2. 另用两个独立引擎执行不计时的固定历史回放。对照输入和历史 token 顺序后，先读取未修改的 logits，记录 top-1、次高分与分差，再强制执行 EXP24 中分批 INT8 的输出历史。每条路径分别检查 384 个合批与分批对应位置。统计自由生成的选词差异和相同历史下的 top-1 差异。某个位置存在并列不能证明性能差异的原因，更不能代替任务质量评测。
3. 执行、数值校验和性能方向分别报告。PASS_WITH_NOTES 时查看 summary.json 中的 notes 与 groups。FASTER_ALL、SLOWER_ALL、MIXED 描述主比较的四轮方向。单卡重复测量不代表多机统计结论。

## 取回数据

```bash
cd "$WORKDIR"
python3 exp25_7b.zip --collect
```

成功后导出 EXP25_results.zip，失败则导出 EXP25_diagnostics.zip。按实际显示的名称取回。发生错误时保留原始诊断数据，不必先重跑。
