# EXP20 · 原生 BF16 与 Fused INT8 的离线性能

在原 AutoDL 实例将 exp20_7b.zip 上传到 /root/autodl-tmp。保留 EXP12 独立环境、本地 Qwen2.5-7B-Instruct 权重与 EXP05 校准文件。无需解压、联网或重新安装。请让其他 GPU 任务先结束。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp20_7b.zip --check && ./venv-int8kv/bin/python exp20_7b.zip
```

--check 核对文件和校准哈希。正式启动后在后台核对 GPU、环境、内核和数值误差。--quick 仅用于短测，会启动四次引擎，正式运行去掉该选项。脚本只在本次子进程内使用实验代码。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp20_7b.zip --status
tail -f "$(cat exp20_sgl/latest)/exp20.log"
```

Ctrl+C 只退出上面的 tail。引擎切换需要重新加载模型。待日志末尾出现结果包或诊断包路径再复制。

```bash
cd /root/autodl-tmp
DIR=$(cat exp20_sgl/latest)
if [ -f "$DIR/exp20_results.zip" ]; then
  ./venv-int8kv/bin/python -m zipfile -t "$DIR/exp20_results.zip" && cp "$DIR/exp20_results.zip" EXP20_results.zip
elif [ -f "$DIR/exp20_diagnostics.zip" ]; then
  cp "$DIR/exp20_diagnostics.zip" EXP20_diagnostics.zip
fi
```

SUCCESS 和 REVIEW 均表示流程已完成。REVIEW 需查看 summary.json 中的 warnings，包括非逐位一致、吞吐排名反转、历史输出变化或进程显存采样不足。FAILED 对应诊断包。

## 测量范围

1. 四个独立引擎依次运行原生 BF16、Fused INT8、Fused INT8、原生 BF16。第一对按预定顺序测试，第二对按相反负载顺序测试。同一对内的负载顺序相同。原生组只在池构造时记录张量信息，保留原始注意力和缓存读写。Fused 复用 EXP19 的 CH_A 量化和融合解码逻辑，保留运行时检查、临时缓冲和预填充逻辑。
2. 两组都使用 8,192 个逻辑缓存槽位，禁用 CUDA Graph、前缀缓存和重叠调度。使用 EXP13 和 EXP17b 的种子生成定长输入。测试 128、1,024、1,920 个输入 token，批量为 1 和 4。每条生成 64 个 token，贪心解码并忽略 EOS。两组的生成内容允许不同。此实验不测问答准确率或线上服务吞吐。
3. 每个负载先运行 3 token 检查，再进行一次完整预热。每个引擎、每种负载计时 4 次，共 96 次。计时覆盖一次非流式 engine.generate 调用，包含预填充、解码和进程通信。吞吐按输出总量除以总计时计算。N→F 和 F→N 都表示 Fused 吞吐除以原生吞吐。先看两种顺序方向是否一致。引擎内的重复计时不能视作独立重启。
4. 另做一次不计入吞吐的调用，约每 100 ms 采样一次显存。仅在双方均取得至少两次工作进程 NVML 样本时报告采样最大值之差，正值表示 Fused 较低。整卡数据仅用于诊断。采样可能遗漏真正峰值，显存分配器也可能保留先前工作负载的内存。KV 张量、静态量化步长、诊断缓冲区与工作区字节数见各组 pool.json。KV 字节减少一半不能直接换算为进程显存节省比例。
