# EXP21 · 单引擎配对测试

目标是测量复用解码注意力输出张量、缓存 Triton 启动函数带来的联合影响。保留 EXP20 的量化、计算内核、分块大小、网格和归约顺序。尚无真实 GPU 测量。请在与 EXP20 相同的环境、GPU 空闲时运行。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp21_7b.zip --check && ./venv-int8kv/bin/python exp21_7b.zip
./venv-int8kv/bin/python exp21_7b.zip --status
tail -f "$(cat exp21_sgl/latest)/exp21.log"
```

--check 校验模型路径、EXP12 环境路径和 EXP05 校准摘要。正式运行还会核对版本与内核。默认后台启动。可选 --quick 仅测试两种形状、8 个 token、2 个区组。正式结果不加该选项。

每种负载先用原 SGLang 注意力路径生成 3 个 token 进行首个解码步的 28 层检查。缓存版与 EXP20 Fused 的输出必须逐元素相等。随后预热两条路径，交替顺序进行 6 个配对区组。每次调用的全部输出 token 必须等于当前引擎基线。任一不符即停止，保留诊断包。EXP20 历史输出不一致或正反顺序排名不同会标记 REVIEW。每条路径在同一引擎内共享缓存，测量不适用于显存对照。报告的比值均是缓存版吞吐除以同轮原版吞吐。

候选路径只支持单 GPU、单流、固定批量 1 或 4、无并发、无 CUDA Graph、无调度重叠的实验配置。每层输出仅供本次前向使用，下一步会覆盖。每次调用有 63 个解码步，原版每层分配一次输出，候选版复用每层独立视图。底层缓存分配器可能已复用显存，不应把减少 1,764 次 torch.empty 调用解释为同等数量的 GPU 分配或性能提升。真实收益需以计时为准。

等日志给出压缩包路径后提取结果。

```bash
cd /root/autodl-tmp
DIR=$(cat exp21_sgl/latest)
if [ -f "$DIR/exp21_results.zip" ]; then
  ./venv-int8kv/bin/python -m zipfile -t "$DIR/exp21_results.zip" && cp "$DIR/exp21_results.zip" EXP21_results.zip
elif [ -f "$DIR/exp21_diagnostics.zip" ]; then
  cp "$DIR/exp21_diagnostics.zip" EXP21_diagnostics.zip
fi
```
