# EXP17   /   解码注意力内融合 CH_A 反量化

原 AutoDL 实例需要保留 EXP12 运行环境、EXP05 scales_64.pt 和本地 Qwen2.5-7B-Instruct。程序不安装包、不下载权重，只在实验进程内替换方法。请让其他 GPU 作业先结束。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp17_7b.zip --check && ./venv-int8kv/bin/python exp17_7b.zip
```

--check 检查文件与校准哈希。GPU 校验在后台正式启动后执行。可选 --quick 只跑短输入、每条生成 16 个 token，不能用于正式结论。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp17_7b.zip --status
tail -f "$(cat exp17_sgl/latest)/exp17.log"
```

Ctrl+C 仅结束日志跟踪。SUCCESS 或 REVIEW 后复制结果。REVIEW 表示已经生成结果，有差异需要先检查 summary.json。FAILED 时请查看状态、所在目录的 exp17_diagnostics.zip 和日志。诊断包带有日志末尾，分享前可先查看内容。

```bash
cd /root/autodl-tmp
DIR=$(cat exp17_sgl/latest)
cp "$DIR/exp17_results.zip" EXP17_results.zip && ./venv-int8kv/bin/python -m zipfile -t EXP17_results.zip
```

## 对照

三组使用相同 INT8 池、相同 CH_A 校准、相同写入和预填充。只改解码。限定单卡、无前缀共享、无图、无调度重叠、Qwen 的 28 个查询头与 4 个 KV 头、每头 128 维。每次请求贪心生成固定长度的序列。

- pair_buf 沿用 EXP16 的整层反量化和预分配 BF16 缓冲，调用原 SGLang 解码注意力。
- staged 先还原整层至相同的 BF16 缓冲，使用新写的分段注意力。
- fused 在新注意力的第一个内核中按物理索引读 INT8 并乘通道步长，保留 BF16 舍入。解码时跳过整层 BF16 中间结果。分段内用 FP32 计算最大分数、指数和以及加权值，第二个内核合并各段。未使用独立的整层还原调用，仍有分段工作区。每个查询头分别读取需要的 K、V，可能因重复加载而变慢。

主要看 fused / staged，固定自定义注意力算法来测融合的净效果。再看 fused / pair_buf 评估实际替换价值。若前者大于 1 而后者小于 1，说明融合对自定义路径有帮助，但整条路径还没超过当前基准。相同进程仍保留对照缓冲，不能据此报告进程峰值显存降幅。本轮没有原生 BF16 组。

## 校验和限制

- 先核对运行环境和解码入口哈希，运行旧的读写与索引检查。7 组随机注意力自测含 63/64/65 边界、不等长请求及 4096、8192 长度。长输入只用于算子自测。引擎保持长度上限 2048，实测负载为 128 或 1024 输入，批量 1 或 4，输出 64。
- 每种负载先预热三组，在 pair_buf 首次解码上对所有 28 层做同输入的注意力比较。每项记录相对 L2 误差和最大绝对差。在合成自测和逐层检查中要求 staged 和 fused 的 BF16 注意力结果相同，且 fused 对已反量化 KV 构造的 FP32 参考相对 L2 不超过 1%。相较 SGLang 输出超过 1% 标记复核，超过 5% 停止。这里的阈值是实验诊断设置，不代表任务精度标准。
- 正式计时使用 6 种不同出场顺序，每个区组每个方案一次。吞吐按总输出 token 除以总调用时间计算，包含预填充和通信。输出偏离历史参考、轮间不一致、方案之间生成序列不同或批调度变化，均标记 REVIEW。注意力归约顺序变化可能引起后续贪心序列分歧，此时要先核对数值和输出，再解释速度。
