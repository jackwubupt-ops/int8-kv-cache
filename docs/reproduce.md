# 复核、重建与运行

[项目首页](../README.md) · [证据目录](evidence.md) · [对照设计](cross-validation.md)

## 只验收已有数据

从仓库根目录运行，使用 Python 3.10 以上版本和标准库。复核读取受信任的仓库源码及结果数据，不安装包、不下载模型、不执行模型回答。

```bash
python3 tools/verify.py
python3 -B -m unittest -q tests.test_offline
```

- [check_tables.py](../tools/check_tables.py) 核查数据清单、容量对照、逐步时间、任务得分以及 160 条长度扫描计时。
- [verify.py](../tools/verify.py) 按 SHA-256 检查每份原始结果和每个应用包，核对 ZIP 完整性和明文目录的逐文件校验值。对 EXP21–28 调用相应公开源码的离线汇总函数，要求原始状态和结果一致。公开数据已清理，复核时不再校验已移除的运行环境。实际 GPU 启动保留依赖检查。EXP23 单独复算公开的原始时间。
- [audit_metrics.py](../tools/audit_metrics.py) 由原始记录复算合批、同批量、数学得分与网格实验。[audit_final.py](../tools/audit_final.py) 核查配对输入、CUDA 事件、单层计时、内核名、检索及代码题得分。早期记录以文件和摘要校验为主。
- 可单独运行 `python3 tools/check_tables.py` 复查结论表。若需要测试 PyTorch 参考包，另行在独立环境安装 `python3 -m pip install -e ".[dev]"`，再运行 `python3 -m pytest -q tests`。

## 构建公开实验程序

```bash
python3 tools/build.py profile
python3 tools/build.py quality
python3 tools/build.py all
```

任选一条。首条构建解码与检索程序，第二条构建质量模块的现有程序，第三条构建全部 23 个程序。默认写入 dist。也接受 EXP28、HumanEval 等原运行编号。脚本只打包，不启动实验。

程序目录按功能命名，运行文件名沿用原编号，以保持状态查询、输入依赖和哈希一致。[快照清单](../tools/snapshots.json)记录文件顺序、归一化时间戳、压缩方式、属性和 SHA-256。公开版使用通用目录和单独哈希，不复原私有机器配置。修改脚本、自动转换换行符或更换压缩实现都可能使重建字节不同。遇到不匹配时先检查源码与 zlib 版本。

## 在已有 GPU 环境中复测

离线研究版本使用 Qwen2.5-7B-Instruct、RTX 4090、SGLang 0.5.4.post3、PyTorch 2.8.0、Triton 3.4.0、CUDA 12.8。运行 EXP28 还需要独立工作目录、模型、EXP12 隔离环境及 EXP05 校准文件。重建 ZIP 并不提供这些外部依赖。

| 变量 | 需要的内容 |
|---|---|
| WORKDIR | 实验工作目录，默认使用 exp12_sgl/runtime/venv，CUDA 12.8 工具链可用 |
| MODEL_DIR | 本地 Qwen2.5-7B-Instruct 权重、配置与分词器目录 |
| SCALE_DIR | 原始 scales_64.pt 与 calibration.json 的目录 |

可用 `INT8KV_VENV` 指定已有的 SGLang 虚拟环境，`INT8KV_CACHE` 指定缓存位置。工具链优先使用工作目录内安装的 CUDA，也可通过 `CUDA_HOME` 或 `PATH` 定位编译器。首次运行请先准备 `exp12_sgl` 目录供各实验共享排他锁。

设置好三个路径后，从仓库根目录执行以下检查。

```bash
python3 tools/build.py profile
APP="$PWD/dist/exp28_7b.zip"
cd "$WORKDIR"
mkdir -p exp12_sgl
python3 "$APP" --source "$SCALE_DIR" --model "$MODEL_DIR" --check
```

通过后去掉 `--check` 才会提交后台运行。原始校准文件 SHA-256 为 `9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3`。[参考校准实现](../modules/quantization/reference/)可以设计新对照，但不同校准参数生成的新文件不应冒充原始尺度。

[任务质量](../modules/quality/)使用不同的入口。真实引擎 GSM8K 支持自然结束和缩批。独立 HumanEval 使用 Transformers 4.57.6 与 BF16 缓存往返模拟，正式计分使用[受限子进程](../modules/quality/src/humaneval/jail.py)。模型代码不可信，只在独立、无敏感凭据的实验环境评分。切勿直接在宿主解释器执行答案。通用 PyTorch 原型的旧代码题入口只有超时等基础限制，不用于正式验收。

## 数据出处

GSM8K 原始题库来源见[数据说明](../data/gsm8k/README.md)与[许可](../data/gsm8k/LICENSE)。HumanEval 题库来自 [OpenAI HumanEval](https://github.com/openai/human-eval)，[MIT 许可](../modules/quality/src/humaneval/LICENSE.HumanEval)。公开结果包含测试题与模型输出，已移除环境快照、主机目录和进程标识。详见[清理说明](publication.md)。未包含模型权重、访问凭证或校准张量。
