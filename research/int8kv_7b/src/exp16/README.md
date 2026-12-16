# EXP16 同一引擎内比较 KV 反量化和缓冲复用

使用 EXP12 已安装环境、EXP05 scales_64.pt 和本地 Qwen 模型。不要并行启动其他 GPU 测试。程序只修改独立工作进程内的行为，默认后台运行。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp16_7b.zip --check && ./venv-int8kv/bin/python exp16_7b.zip
```

--check 查文件和校准摘要。正式启动后检查版本、SGLang 池与解码源码哈希，然后进行 GPU 自测、独立计时与单引擎实验。--quick 只测短输入及 16 个输出，跳过历史长输出摘要的核对。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp16_7b.zip --status
tail -f "$(cat exp16_sgl/latest)/exp16.log"
```

Ctrl+C 仅退出日志跟踪。SUCCESS 或 REVIEW 后复制压缩包，REVIEW 需先核对告警。FAILED 时请查看 --status 和运行目录里的 exp16_diagnostics.zip，分享前可核对末尾日志内容。

```bash
cd /root/autodl-tmp
DIR=$(cat exp16_sgl/latest)
cp "$DIR/exp16_results.zip" EXP16_results.zip && ./venv-int8kv/bin/python -m zipfile -t EXP16_results.zip
```

## 方案

- 保持相同的 CH_A INT8 写入、预填充和 8193 槽位物理池。pair 同时还原整层 K 和 V。active 只还原当前解码用到的物理位置。两者每次调用均申请 BF16 临时张量。pair_buf 和 active_buf 分别改为复用一组预先分配的整层 K、V 临时张量。原地复用限于当前单卡、单流、禁用调度重叠及 CUDA Graph 的同步推理配置，不能直接推广到并发服务。
- 每种负载先给四个方案各预热一次。每个计时区组内四种方案各运行一次，使用平衡拉丁方，两轮共 8 个区组。四种方案在每个出场位置各两次。所有调用在同一个引擎内串行进行。每次请求之间切换模式，工作进程在解码时回传模式编号、解码步数和一层累积索引数量。每个方案首次解码逐层核对 28 层 K、V，各轮输出与本组预热参考核对，正式版另外检查历史摘要。
- 主要比较 active / pair，次要比较 active_buf / pair_buf、pair_buf / pair、active_buf / active。比值大于 1 表示分子方案吞吐更高。每个负载用总输出量除以总调用时间，包含预填充、引擎通信与各组共用的控制开销。summary.json 还包括分区组比值和胜出次数。固定合成输入，不测任务准确率、单请求流式延迟或相对原生 BF16 的性能。所有模式共享已分配的临时空间，不能用本实验推断各自的进程显存差异。
- micro.json 使用 CUDA 事件测单层反量化，复用相同输入、输出和步长表。每种槽位数量比较全量、连续索引和随机分散索引，6 组各 100 次调用。记录每次平均微秒数及其中位数。属于热缓存下的合成测试，可能包含主机提交间隙，不代表实际请求的槽位布局或完整引擎延迟。
- 本地保留每轮原始输出、运行计划、配置、环境摘要、校验记录、微测试和汇总。遇到输出变化或批调度偏差，先查 summary.json 的 warnings 再比较吞吐。
