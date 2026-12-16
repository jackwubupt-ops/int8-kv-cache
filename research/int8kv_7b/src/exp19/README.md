# EXP19 · CH_A INT8 在 GSM8K 上自由生成

将 exp19_7b.zip 放到原 AutoDL 实例的 /root/autodl-tmp 即可。保留 EXP12 的独立环境、Qwen2.5-7B-Instruct 模型、EXP05 的 scales_64.pt 与 EXP09 使用的 GSM8K 测试文件。无需安装依赖。仅在实验进程内切换 Attention 实现。请让其他 GPU 任务先结束。

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp19_7b.zip --check && ./venv-int8kv/bin/python exp19_7b.zip
```

--check 校验本地文件、校准哈希和测试集 SHA-256，正式启动后另做 GPU、内核及 28 层检查。默认数据路径为 int8-kv-cache/data/gsm8k/test.jsonl，可通过 --data 指定原始文件。如需冒烟测试，可单独加 --quick 仅跑 4 题，正式运行去掉此项。程序默认在后台运行。

```bash
./venv-int8kv/bin/python exp19_7b.zip --status
tail -f "$(cat exp19_sgl/latest)/exp19.log"
```

Ctrl+C 只退出 tail。日志出现 SUCCESS 或 REVIEW 和结果包路径时，说明实验已完成。REVIEW 会标记非逐位相同的注意力输出、截断或答案格式问题。出现 FAILED 时请保存诊断包。

```bash
cd /root/autodl-tmp
DIR=$(cat exp19_sgl/latest)
if [ -f "$DIR/exp19_results.zip" ]; then
  ./venv-int8kv/bin/python -m zipfile -t "$DIR/exp19_results.zip" && cp "$DIR/exp19_results.zip" EXP19_results.zip
elif [ -f "$DIR/exp19_diagnostics.zip" ]; then
  cp "$DIR/exp19_diagnostics.zip" EXP19_diagnostics.zip
fi
```

## 预设分析

- 从官方测试文件 1,319 行中排除 EXP06 与 EXP09 的 160 个题号及文本重复题。剩余问题按 SHA-256 对字符串 EXP19-7104- 加十进制行号所得的摘要排序，取前 128 题。三条路径共用相同提示和题目顺序。
- Batch 为 4。首先用首批输入做 3 token 检查，不计分。正式评测轮换三条路径的执行顺序，按贪心策略独立生成，最多 1,024 个 token。模型遇到 EOS 后停止，实际批量可随之缩小。不同路径的历史和后续调度可不同。本实验衡量整条推理路径的实际答题表现。
- 保留 EXP09 的最终数字框解析函数。正常 EOS 且最后一个可解析的数字框与标准答案数值相同才得分。截断或最后的框无效一律计错。完整输出和逐题判分见 rows.json。
- 主比较为 Fused 减 Pair_buf。报告准确率差、两边各自独有的正确题目和精确双侧 McNemar 检验。Fused 对 Staged、Staged 对 Pair_buf 用作探索。summary.json 还记录首次序列差异、数字框变化、截断与漏框题号。未预设等效界限，不能由不显著推出等效。
- 三条路径均使用 CH_A INT8 缓存。本轮不比较原生 BF16，不测服务吞吐和显存。
