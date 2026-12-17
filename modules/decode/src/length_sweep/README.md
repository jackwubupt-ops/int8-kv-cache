# EXP23 · 近 4K 和近 8K 的长输入

本次只测离线固定输入长度下的完整生成调用。主比较为 8,064 个输入 token、批量 1 时 Cached 对原生 BF16 的吞吐差。每条请求强制生成 64 个 token，包含预填充、解码和进程通信。另测 3,968 × 1、3,968 × 2、1,920 × 1、1,920 × 4。按预设顺序报告全部四轮和均值方向，不用单次最快结果代表整体。这里以总输出 token 数除以总秒数计算合并吞吐。

在原先的 工作目录运行。使用 EXP12 环境、EXP05 校准数据和本地模型，不下载依赖。保持 GPU 空闲。

```bash
cd "$WORKDIR"
python3 exp23_7b.zip --check && python3 exp23_7b.zip
python3 exp23_7b.zip --status
tail -f "$(cat exp23_sgl/latest)/exp23.log"
```

默认后台启动。--check 只核对本地文件与校准摘要，正式启动时进行 GPU 预检。--quick 可单独做 3 组输入的流程短测，只跑 8 个输出 token，不能作为正式结果。正式测试在同一张 GPU 上分四轮依次启动原生 N 与 INT8 引擎 F，顺序为 NF、FN、FN、NF。第 2、4 轮反转负载。每个引擎每种形状先短测和预热，再计时 4 次。原生共 80 次，INT8 中的原版与复用版各 40 次。

维持共享池 8,192 个逻辑槽位，按单请求长度选用 32、64 或 128 个分块，预留 7.219 MiB 工作区。逐步检查解码长度和总槽位。每种负载在首次解码步逐层核对，要求同轮两条 INT8 路径输出完全相同。原生与 INT8 之间允许选词不同。1,920 两组会对照 EXP22 输出摘要。长输入由重复 token 构造，无法衡量检索、长文本质量、真实服务容量或在线性能。只适用于当前单卡单流无重叠配置。

在 SUCCESS 或 REVIEW 后取回结果，FAILED 后取回诊断。REVIEW 可由跨轮速度排名变化或历史基准变化触发。

```bash
cd "$WORKDIR"
D=$(cat exp23_sgl/latest)
for k in results diagnostics; do
  if [ -f "$D/exp23_${k}.zip" ]; then
    python3 -m zipfile -t "$D/exp23_${k}.zip" && cp "$D/exp23_${k}.zip" "EXP23_${k}.zip"
  fi
done
```
