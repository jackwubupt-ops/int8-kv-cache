# EXP09 · 128 道新题，四组独立作答

在 AutoDL 上把压缩包放到 /root/autodl-tmp。无需解压，沿用 EXP08 的 Python 环境、Qwen2.5-7B-Instruct 权重和 EXP05 校准文件。默认运行不会改动 EXP05 至 EXP08 的已有结果。

## 启动与检查

```bash
cd /root/autodl-tmp
source venv-int8kv/bin/activate
python exp09_7b.zip --check && python exp09_7b.zip
```

预检核对数据、模型配置文件是否存在、校准 SHA256 和抽样，完成后进入后台。模型加载和实际 CUDA 检测发生在后台。启动时打印日志路径。另开终端或重连后可运行

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp09_7b.zip --status
```

默认目录为 exp05_7B_20261213_231302_ob7rlcec/exp09_main_n128_b4/。状态为 SUCCESS 且有 exp09_results.zip 表示已完成。查看实时日志可执行

```bash
tail -f /root/autodl-tmp/exp05_7B_20261213_231302_ob7rlcec/exp09_main_n128_b4/exp09.log
```

按 Ctrl+C 可退出日志查看。每完成一个配置的一批输出就原子保存 rows.json。断电或失败后，用原命令续跑。程序会验证实验设置并跳过已完成的批次。已完成的实验不会被重跑。若想单独复测，指定 --name repeat。仅启动一个任务。磁盘上的旧实验数据不会被删除。

## 数据与设置

- 优先查找实验目录内的 GSM8K 测试文件及相关实验 ZIP，缺少时从 OpenAI 的固定 GitHub 提交下载 test.jsonl。只使用本地文件可加 --offline。指定文件时加 --data /绝对路径/test.jsonl。预检和正式运行均传入相同参数。
- 期望 1319 条测试数据，检查 EXP06 全部 32 个已知零基题号、题干和标准答案。逐字节 SHA256 若与 EXP06 不同，记录提示及实际哈希。锚点一致不足以证明其余题目与原文件完全相同。
- 排除 32 题和重复题面后用种子 7104 不放回抽取 128 题。使用统一英文提示，每批 4 题，最多 1024 个新 token。BF16、TH_A、CH_A、MIX_A 在每批中分别执行独立贪心生成，不共享生成历史。新提示、样本和批量设置有别于 EXP06，只做本轮组内配对比较。
- TH_A 逐 token、逐 KV 头动态量化，CH_A 全层静态通道量化，MIX_A 仅第 0 和 27 层使用静态通道步长。EXP08 的校准文件哈希已固定，按各层 k_absmax 和 v_absmax 除以 127 取步长。预填充和解码都模拟 INT8 舍入后还原，实际缓存为 BF16，不用于测量显存或吞吐。
- 以正常结束且最后一个完整数值框匹配标准答案为正确。采用十进制数值比较，允许千分位、百分号和部分简单单位。未正常结束、缺框或格式无法解析均计错并单列，保留原始文本以便复核。百分号按数值部分比较，不自动换算小数。两个失败标记可重叠。
- 主要比较 MIX_A 相对 CH_A 的逐题对错。summary.json 列出两组分别独对的题号、百分点差和双侧精确 McNemar 检验。其他配对用于探索。没有检出差异不能证明等效。

## 常见情况

- 快速小样本试跑可执行 python exp09_7b.zip --samples 4 --foreground。该试跑与正式实验分目录，取正式样本前 4 题。正式运行仍执行默认命令。
- 显存不足时先检查其他 GPU 任务。需要减小批量时执行 python exp09_7b.zip --batch 2，查询也加 --batch 2。此时会从头开始单独的实验。
- 如果下载失败，可指定已有测试文件，或提供报错日志及本地测试数据路径。若遇到校准哈希错误，应找到原 EXP05 目录并指定 --source，不建议绕过校验。
