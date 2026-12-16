# EXP14   /   INT8 KV Cache 的写入和读取分别能优化多少

在原 AutoDL 实例保留 EXP12 的独立运行环境、Qwen 模型、EXP05 校准文件。GPU 空闲时运行。无需安装依赖。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp14_7b.zip --check && ./venv-int8kv/bin/python exp14_7b.zip
```

--check 检查本地路径和校准文件摘要。后台启动后，probe 先核对版本和缓存池源码摘要，再编译内核并对照 PyTorch。四组自测覆盖取整边界、不同位置索引、非连续源数据、未写位置和最长批次。失败时中止，不会把回退到旧代码的结果计为优化成功。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp14_7b.zip --status
tail -f "$(cat exp14_sgl/latest)/exp14.log"
```

Ctrl+C 只结束日志跟踪。SUCCESS 或 REVIEW 后取结果。REVIEW 时请查看 summary.txt 的 WARNING。FAILED 时运行目录中会尽量生成 exp14_diagnostics.zip，含日志末尾，分享前可先核对内容。

```bash
cd /root/autodl-tmp
DIR=$(cat exp14_sgl/latest)
cp "$DIR/exp14_results.zip" EXP14_results.zip && ./venv-int8kv/bin/python -m zipfile -t EXP14_results.zip
```

## 设计

- native 使用原生 BF16。int8 复跑 EXP13 的 CH_A INT8。write 只把 K/V 量化和写入池合并到一次 Triton 调用。read 只把每个缓冲的反量化和 BF16 转换合并。both 同时启用这两项。所有 INT8 方案仍按整层还原，未融合注意力计算。改动仅对独立工作进程有效。
- 四组负载为输入 128 和 1024，批量 1 和 4，输出 64 个 token。输入由 EXP12 的种子序列生成。固定贪心，忽略 EOS。每个负载和接口先预热一次，再计时五次。单请求另外测流式首 token 和后续 token 延迟。按工作进程或整卡采样显存，注意 scope。最大采样值不保证捕获峰值。
- 主要指标为各负载 both / int8 非流式吞吐比。吞吐用输出 token 总数除以总调用秒数，包含预填充与引擎通信。单项对照用于评估各改动在当前实现中的作用。四种 INT8 路径应产生相同的 token。另核对 EXP13 原 INT8 的输出摘要，原生 BF16 不做逐 token 相同的要求。
- 先核对输出，再比较吞吐。检查是否优于 native 时参照 over_native。单次运行固定顺序，微小波动可能来自时钟和顺序效应。若需复验，可在保存首次结果后加 --reverse 反向启动各个引擎，另存第二个运行目录的结果。--quick 用于短测，取两组短输入和 16 个输出，不核对 EXP13 全长输出摘要。
