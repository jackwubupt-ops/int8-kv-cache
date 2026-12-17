# HumanEval 独立补充验收

在$WORKDIR 目录，用 Python 虚拟环境 启动压缩包，无需解压、联网或安装新依赖。请使用独立、无敏感凭据的实验实例。不要在排队或生成时替换程序或源文件。

    cd "$WORKDIR"
    python3 humaneval_7b.zip --check && python3 humaneval_7b.zip
    python3 humaneval_7b.zip --status
    tail -f "$(cat humaneval_supplement/latest)/run.log"

程序默认在后台运行。Ctrl+C 只退出 tail。WAITING_GPU_LOCK 表示排队等待 EXP28 等任务释放 exp12_sgl/active.lock，不会加载 CUDA。拿到锁后才开始 GENERATING，未使用该锁的其他 GPU 进程需要自行避开。生成结束后先保存 HumanEval_generations.zip，再释放 GPU，进入 CHECKING_JUDGE 和 SCORING。评分期间保持实例开机。SUCCESS 后执行

    python3 humaneval_7b.zip --collect
    python3 -m zipfile -t HumanEval_results.zip

收集会更新工作目录内的同名副本。每次运行的文件在 humaneval_supplement 下独立保留。中断后用 --resume 恢复最近一次任务，已完成的整批生成不会重复。评分中断将从已保存的生成结果重新计分。--foreground 可前台运行。默认模型路径 models/Qwen2.5-7B-Instruct，默认校准目录 calibration。需要改路径时用 --model 和 --source 指定。

## 独立评分与执行边界

生成的 Python 代码应视作不可信输入。建议在一次性、无凭据的隔离实例中评分。程序只在 Linux x86-64 的受限子进程内运行候选解。每题独立启动 Python -I -S -B，清理环境和继承文件描述符，若为 root 则先降权，限制 CPU 3 秒、墙钟 5 秒、虚拟地址空间 512 MiB，预载指定标准库，设置 no_new_privs 和 seccomp 系统调用白名单，拒绝文件访问、网络和创建新进程。检查不通过会中止评分。不要为获得分数而绕过这些限制。该机制依赖宿主内核，不保证能防御蓄意攻击或恶意答案伪造分数。

若只希望在 GPU 服务器上生成，可在首次启动时加 --generate-only。若评分不可用，SCORING_FAILED 或 GENERATED 状态下使用 --collect，取出 HumanEval_generations.zip，和同一版 humaneval_7b.zip 一起放到受支持的独立 Linux x86-64 环境。Python 3.10+，仅需标准库。

    python3 humaneval_7b.zip --self-test
    python3 humaneval_7b.zip --evaluate HumanEval_generations.zip --foreground
    python3 humaneval_7b.zip --collect

## 固定协议

- 数据来自 https://github.com/openai/human-eval ，data/HumanEval.jsonl.gz，SHA-256 b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef，MIT 许可见 LICENSE.HumanEval。原始 164 题，按编号固定顺序，不把参考答案或测试脚本呈现给模型。
- Qwen2.5-7B-Instruct，Transformers SDPA，batch 4，左填充，各配置独立贪心生成一次，上限 1024 个新 token。取第一个 Python 或无语言标识的围栏代码块，缺结束围栏则取到文本末尾，无围栏则用全文。保留题面提供的导入和辅助函数，要求候选给出完整同名函数。无人工修补、重采样或参考答案补全。
- BF16 基线。TH_A 对每个 token、每个 KV 头动态取绝对最大值。CH_A 用 EXP05 固定 64 样本校准的每层、每头、每通道静态尺度。K、V 分别采用对称 INT8，范围 -127 到 127，prefill 和 decode 均在写入 BF16 缓存前做量化再反量化。沿用 EXP09 的数值路径。不能据此推断 SGLang 融合内核的精度或性能。
- 本地 chat 版 greedy Pass@1 等于通过原始 check 的题数除以 164。截断答案照常测试并单列。格式、超时、受限导入和其他失败都保留在分母内。先要求官方参考解 164/164 通过。受限库和完整函数抽取可能使结果与其他榜单不同。
- 主对照 CH_A 减 BF16。记录两侧独有通过题号及双侧精确 McNemar p 值。其余配对仅探索，不以不显著推断等效。结果包包含 summary.txt、metrics.json、scores.csv、scores.json、protocol.json、predictions.json。原始文本仅供审计，切勿在普通解释器中直接执行。
