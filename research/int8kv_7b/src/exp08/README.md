# EXP08 · Qwen2.5-7B-Instruct 混合粒度实验

从 AutoDL 数据盘根目录运行，使用已有模型和 venv。无需解压或联网。建议沿用 EXP06 的 torch 2.8.0 和 transformers 4.57.6。

```bash
cd /root/autodl-tmp
source venv-int8kv/bin/activate
python exp08_7b.zip --source exp05_7B_20261213_231302_ob7rlcec
```

复制终端打印的 tail -f 命令。Ctrl+C 仅退出日志查看。每次运行在 EXP05 下新建独立目录。最后检查 status.txt 和 exp08_results.zip。需要快速检查环境时，另加 --samples 1 --tokens 4 --foreground。正式运行时无需这些参数。若提示校准结构或指纹不符，请保留失败日志，请勿手动放宽检查。

## 实验设计

使用 16 条新编英文输入（8 道计算题和 8 条其他任务）。每条先用 BF16 贪心生成，再向各组逐步喂入完全相同的 token。首条输入复查 BF16 重放 logits。各组在 prefill 和 decode 阶段均对每层新写入的 K、V 做对称 INT8 舍入和反量化，存回 BF16 DynamicCache，使用 SDPA。未量化 Q、P。对照包括全动态 TH_A、全静态 CH_A，以及仅第 0、27 层静态的 MIX_A。独立实现，无需修改项目源码。

读取 EXP05 的 scales_64.pt，核对 calibration.json 中的 SHA256，若存在 EXP06 的 protocol.json 也核对其哈希。用各层每头通道最大值与中位数之比的头间最大值识别 K 和 V 两块 absmax 数据。根据首条 BF16 预填充的通道幅值与存储值之比区分原始 absmax 和已经除以 127 的步长。这是启发式单位识别。具体字段、判断依据和结果写入 protocol.json。校准结构无法识别或检查未通过时终止。

## 如何读数

- summary.txt 按输入等权汇总。每条最多 48 个 decode 预测位置，包含遇到的 EOS 预测，排除 prefill 后第一次预测。
- KL(BF16 || 候选) 越小，分布越接近 BF16。top1_match 是首选 token 的一致率，越高越好。两个差值均为 MIX_A 减对照组。负值有利于混合方案。
- 95% 区间按输入成对重抽样 4000 次，种子 7104，仅作探索。输入数少且人为选取，不能外推到整个任务集。
- rows.json 保存输入、参考 token 和逐位置结果，其中数组第 0 项为 prefill。summary.json 保存汇总。protocol.json 保存实验设置。
- 本轮不测自由生成准确率、真实 INT8 驻留显存或吞吐。不要将这里的 KL 数值与 EXP05 的 attention 相对 L2 百分比直接比较。
