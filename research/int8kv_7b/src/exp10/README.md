# EXP09 补测和 EXP10 算子验证

整个包沿用原来的 Python、GPU、模型、scales_64.pt 和 EXP09 结果。无需解压、联网或重新校准。

```bash
cd /root/autodl-tmp
source venv-int8kv/bin/activate
python exp10_7b.zip --check && python exp10_7b.zip
python exp10_7b.zip --status
```

预检核对原始 EXP09 rows.json 和校准文件的 SHA256，检查模型配置文件是否存在。GPU 检查在后台运行。默认输入是 exp05_7B_20261213_231302_ob7rlcec/exp09_main_n128_b4/，也可用数据盘根目录的 EXP09_results.zip 代替已移走的 EXP09 目录。改了 EXP05 或模型路径时加 --source 或 --model。保持 EXP09 原始包不变。

启动后会打印日志路径。按 Ctrl+C 退出 tail -f 不影响后台任务。每次启动都会新建 exp10_时间戳_随机串 目录，不覆盖已有实验，未实现跨进程断点续跑。重复执行 --status 可查看最近一次启动的任务。SUCCESS 代表程序跑完，补测是否全部完成请结合 sensitivity.txt 判断。成功后上传该次的 exp10_results.zip 即可。

## 阶段一 · EXP09 长度敏感性

默认先运行。只做这一阶段可加 --only replay。目标是第 236 题 BF16、CH_A、MIX_A 和第 322 题 TH_A。为保持批次形状，按原顺序复跑对应的 4 个四题批次，不同配置分别执行。只对四条截断输出尝试更新。原始记录不变。第 944 题已结束，保留原判。上限提高到 2048，不保证重复推理一定能结束。

同一批次四条答案的全部旧 token 前缀均须完全相同，且目标答案正常结束，才将新的判分计入补测表。前缀变化为 prefix_mismatch，再次截断为 still_capped。两者都保留原分，出现任一情形会标记 INCOMPLETE。该表只反映补测影响，主结果始终以 EXP09 原始 1024 上限为准。replay.json 保存四个目标的完整重跑输出。sensitivity.json 和 sensitivity.txt 保存配对统计。

## 阶段二 · EXP10 静态通道量化 CH

只做这一阶段可加 --only operator。如果第一阶段成功、第二阶段失败，第一阶段的文件仍在原输出目录中。已有补测时无需重复第一阶段。

- 从 EXP09 原始题序每 8 条取 1 条，共 16 条。每次输入题面、同一指令及 BF16 回答的前 64 个 token。读取未改写的模型 SDPA 输入，在各层最后 16 个位置做局部、有因果掩码的矩阵计算。这里采用整段前向获取真实输入，未替换模型本身的推理路径。
- 维度为 28 个 Q 头、4 个 KV 头、每头 128 维。每 7 个 Q 头共享 1 个 KV 头，按头分组。每次运算 112 行，每 16 行对应一个 Q 头。只在序列末端补零对齐，softmax 前屏蔽未来及补零位置。
- 参考输出为捕获的 BF16 输入升为 FP32 后的 attention。A_KV 使用固定通道步长对 K、V 量化后还原。Q_only 将 K 步长逐通道折入 Q，对每行重新求步长并量化 Q，用 CUDA INT8 输入、INT32 输出的矩阵乘计算 QK，再用浮点计算 PV。B_QP 还把 softmax 后的概率按行量化，使用整数乘法计算 PV，恢复 P 行步长及 V 通道步长。softmax 始终使用 FP32。Q_vs_A 和 B_vs_Q 是相邻方案的相对 L2 差异。
- 使用 torch._int_mm，依赖原 torch 2.8 CUDA 环境。程序先执行整数乘法自检，不支持或数值不符会停止并报错。对 QK、PV 各 1792 个乘积逐一对照。对照使用关闭 TF32 的浮点矩阵乘，输入为已量化整数，累加长度最多 1024，绝对和不超过 1024 × 127²，小于 2²⁴，因此可在 FP32 中精确表示。精确对齐只验证整数乘法执行，不代表量化没有误差。
- 误差按位置跨 28 个头计算相对 L2，再对位置、层和输入等权求平均。operators.json 记录每个输入的分层均值。operator_summary.json 与 operator_summary.txt 汇总。第 0 层对应数组下标 0。通过检查不代表推理加速、显存节省或端到端任务表现，后续仍需缓存和服务实测。
