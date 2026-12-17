# EXP22 · 独立启动复测与原生 BF16 对照

主指标是 Cached 对 Fused 在固定组合中的吞吐变化。次指标是 Cached 对原生 BF16 的吞吐变化。不要将不同历史实验的百分比相加。正式测试复用 EXP12 独立环境、EXP05 的 scales_64.pt 和本地 Qwen2.5-7B-Instruct 权重。保留原目录，无需联网安装。

```bash
cd "$WORKDIR"
python3 exp22_7b.zip --check && python3 exp22_7b.zip
python3 exp22_7b.zip --status
tail -f "$(cat exp22_sgl/latest)/exp22.log"
```

默认后台启动，正式测试不使用 --quick。--quick 只检查两种负载、每条请求 8 个输出 token、一轮两次启动。仅支持当前单 GPU、无调度重叠、单流、无图捕获的实验环境。

## 设计

N 为原生 BF16 引擎，F 为同一引擎内交替测量的两种 INT8 路径。四轮分别采用 N→F 正序、F→N 逆序、F→N 正序、N→F 逆序。每次启动先做短验证，每种形状均预热两次，再计时八次。每条请求固定输出 64 个 token，六种形状沿用 EXP21。轮次与进程都在同一台机器上顺序执行，仍可能存在温度或频率的时间相关性。

- N 每种形状计时 8 次。F 每种形状完成 4 组原版 Fused 与 Cached 的配对。两种先后顺序各 2 组。合计原生 192 次、Fused 96 次、Cached 96 次。
- 各路径吞吐以各自的总输出 token 数除以总耗时。报告每轮的变化率和每种输入形状的变化率，关注每轮方向是否一致及 1,920 × 4 的退化。重复调用不视为不同设备样本。
- 原生和 INT8 允许生成不同序列。每条路径必须逐次及跨轮复现自己的输出，Cached 必须与同轮 Fused 完全一致。首个解码步逐层校验。沿用 EXP21 的诊断阈值，不据此推断任务准确率、线上吞吐或进程峰值显存。
- REVIEW 表示需要检查顺序、跨轮排名或参考输出等提示。SUCCESS 仅说明校验完成，两种状态均保留实测增减。FAILED 时上传诊断包。

```bash
cd "$WORKDIR"
D=$(cat exp22_sgl/latest)
for k in results diagnostics; do
  if [ -f "$D/exp22_${k}.zip" ]; then
    python3 -m zipfile -t "$D/exp22_${k}.zip" && cp "$D/exp22_${k}.zip" "EXP22_${k}.zip"
  fi
done
```
