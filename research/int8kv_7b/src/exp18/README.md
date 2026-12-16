# EXP18 固定历史回放

在原 AutoDL 数据盘上传 exp18_7b.zip。复用 EXP12 环境、EXP05 校准文件和 Qwen2.5-7B-Instruct 权重。EXP17b 的输入、自由生成轨迹和结果包哈希已嵌入 base.json。无需联网或覆盖历史文件。请让其他 GPU 作业先完成。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp18_7b.zip --check && ./venv-int8kv/bin/python exp18_7b.zip
./venv-int8kv/bin/python exp18_7b.zip --status
tail -f "$(cat exp18_sgl/latest)/exp18.log"
```

--check 只检查路径和校准文件哈希。正式运行会在后台检查环境与内核。可选 --quick 仅检查输入长度 1024、批量 1 的前 8 个位置。正式实验不要加 --quick。

## 实验设计

4 组负载各跑 Pair_buf、Pair_buf 重复、Staged、Fused。每次固定使用 EXP17b 中 Pair_buf 的输出历史。每步先在采样前拷贝原始 logits，再强制生成参考 token。程序逐步核对输入、缓存调度与最终返回的参考序列。所有替换仅限当前实验进程。

位置从 1 开始，第 1 个位置由预填充产生，第 2 至 64 个由解码产生。每个位置按原始 logits 的 argmax 评分，同分时取最小词表下标。margin 为最高分与次高分之差，0 表示并列。KL 用 FP64 计算，方向为参考分布到候选分布，单位为 nat。参考路径本身也使用 CH_A INT8。相同 token 历史仍允许层内表示和缓存值发生变化。这项实验不测任务正确率或速度。

## 结果

SUCCESS 或 REVIEW 说明已完成。REVIEW 表示存在非逐位相同的注意力结果、预测差异或复现问题，需检查 warnings。FAILED 时查看诊断包。待日志末尾显示 zip 路径，再复制对应文件。

```bash
DIR=$(cat exp18_sgl/latest)
if [ -f "$DIR/exp18_results.zip" ]; then
  python -m zipfile -t "$DIR/exp18_results.zip" && cp "$DIR/exp18_results.zip" EXP18_results.zip
elif [ -f "$DIR/exp18_diagnostics.zip" ]; then
  cp "$DIR/exp18_diagnostics.zip" EXP18_diagnostics.zip
fi
```

summary.json 含按负载统计和重复对照。first.json 复查 EXP17b 三路首次分歧，数组顺序为 Pair_buf、Staged、Fused。flips.json 包含回放中所有逐对 top1 差异。同一位置可出现多次。trace 文件只保存摘要，rows.json 中的强制输出只用于检查回放。
