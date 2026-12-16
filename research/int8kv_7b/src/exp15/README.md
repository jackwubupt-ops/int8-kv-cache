# EXP15   /   解码时按需还原 KV

复用原 AutoDL 实例的 exp12_sgl/runtime、EXP05 校准文件及模型。无需下载。先确保 GPU 空闲。此程序只在当前工作进程内修改 SGLang 的运行方式。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp15_7b.zip --check && ./venv-int8kv/bin/python exp15_7b.zip
```

--check 只核对文件及校准哈希。正式启动后，先核对环境和池源码，再做 GPU 自测。--quick 只测短输入，--reverse 可反转引擎顺序，两者均可省略。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp15_7b.zip --status
tail -f "$(cat exp15_sgl/latest)/exp15.log"
```

Ctrl+C 退出跟踪。状态 SUCCESS 或 REVIEW 时复制结果，REVIEW 表示需要核对输出或采样告警。

```bash
cd /root/autodl-tmp
DIR=$(cat exp15_sgl/latest)
cp "$DIR/exp15_results.zip" EXP15_results.zip && ./venv-int8kv/bin/python -m zipfile -t EXP15_results.zip
```

FAILED 时查看 --status 和运行目录中的 exp15_diagnostics.zip。诊断包包含末尾日志，分享前可核对内容。

## 对照与判读

- native 使用原生 BF16。full 沿用 EXP14 的 both 路径，分别还原整层 K 和 V。pair 在解码时使用一次 Triton 调用还原整层 K、V。active 在同一读取内核中只对当前请求的物理位置执行反量化。三个 INT8 方案的预填充都采用 full 路径。
- 主要比较 active / pair，衡量按索引还原的额外收益。pair / full 也含引擎适配开销。active / full 判断总收益，active / native 判断与原生的差距。比值大于 1 代表分子方案吞吐更高。
- active 仍分配整层大小的 BF16 临时缓冲，保持原物理槽位编号，仅填充本步参与注意力的槽位。它没有把反量化融合到注意力计算中，也没有压缩临时缓冲。限定本测试的单卡、单线程解码调用、禁用前缀共享、关闭图和重叠调度的离线配置。
- 预检用 4 组原读写测试，以及 4 组随机索引检查，验证新内核的已选槽位值与未选槽位保护。pair 和 active 首次解码预热还会在 28 层逐层检查 K、V，并核对槽数与索引。若接口不兼容或这些检查失败，停止运行。正式测试对照 full 逐 token 比较，同时核对 full 与已归档的 EXP13 INT8 输出摘要。
- 沿用 128/1024 输入、批量 1/4、固定生成 64 个 token、预热一次、每种负载 5 次计时。吞吐用非流式输出总量除以总调用秒数，包含预填充与通信。批量 1 另测流式延迟。显存为采样最大值，注意 scope。固定顺序的小幅差异应当复测。结果不用于评估任务准确率。
