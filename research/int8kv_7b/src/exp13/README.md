# EXP13 离线性能测试

保留 EXP12 的 exp12_sgl/runtime、Qwen2.5-7B-Instruct 本地权重、EXP05 的 scales_64.pt。请在原 AutoDL 实例上运行。先确认 GPU 没有其他负载。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp13_7b.zip --check && ./venv-int8kv/bin/python exp13_7b.zip
```

--check 只查文件和校准摘要。后台任务先核对 EXP12 的依赖版本、缓存池源码摘要和 GPU，再依次启动三个独立离线引擎。不安装依赖，不下载权重。可选 --quick 仅用于短测，单次使用，不能替代正式测量。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp13_7b.zip --status
tail -f "$(cat exp13_sgl/latest)/exp13.log"
```

Ctrl+C 只退出上述日志跟踪。等待 SUCCESS 或 REVIEW 再复制结果。REVIEW 表示存在一致性或采样警告，请检查 summary.txt。如果为 FAILED，请查看日志末尾和运行目录中的 exp13_diagnostics.zip。

```bash
cd /root/autodl-tmp
DIR=$(cat exp13_sgl/latest)
cp "$DIR/exp13_results.zip" EXP13_results.zip && ./venv-int8kv/bin/python -m zipfile -t EXP13_results.zip
```

## 如何解释结果

- native 使用原生 BF16 读写。reference 使用 CH_A 量化、立即反量化并以 BF16 常驻。int8 使用相同量化规则，以 INT8 常驻，在读取时还原整层缓存。后两组应比较输出 token 的一致性。原生组提供性能基准。
- 默认输入是根据 EXP12 的四条 token 序列重复和截取而成的定长负载。长度 128 和 1024，批量 1 和 4。每个请求贪心生成 64 个 token，忽略 EOS。每种配置和接口先预热 1 次，再测 5 次。关闭 CUDA Graph、前缀缓存和重叠调度，设定 8192 个 token 的池容量上限。不可据此判断任务准确率或线上服务性能。
- out_tok/s 用非流式输出 token 总数除以调用总用时，包含预填充、解码、引擎进程通信等。batch_ms 取批次耗时中位数。INT8/native 大于 1 表示该负载下 INT8 吞吐更高。
- 批量 1 另做流式测试。TTFT 是发起调用到首个输出 token 的耗时，TPOT 是首个至最后一个 token 的时间除以输出长度减一。表中给出中位数。无法确认首个 token 到达时刻或输出不一致时留空并标记 REVIEW。
- 显存按每组负载采样。优先读取工作进程 NVML，必要时退回整卡 NVML 或 nvidia-smi 前后快照。注意 scope 和 samples。采样最大值可能低于实际峰值。缓存池字节数单独记录，不能直接作为进程显存。
- results 包含 plan.json、环境和引擎设置、池记录、逐轮输出与计时、汇总和状态。每个模式单次执行，结果可能受执行顺序、GPU 频率与其他负载影响。
