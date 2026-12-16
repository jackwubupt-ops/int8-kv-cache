# EXP12 · AutoDL 单卡 SGLang 离线引擎与 INT8 KV 缓存接入

目标为 EXP11 所用的 Linux x86_64、Python 3.10.8、RTX 4090、Qwen2.5-7B-Instruct。此包包含运行脚本，不包含模型、校准张量或通用依赖。首次运行需联网下载若干 GB。已有实验目录和原虚拟环境保留。

## 运行

将完整的 exp12_7b.zip 放入 /root/autodl-tmp，无需解压。

\`\`\`bash
cd /root/autodl-tmp
source venv-int8kv/bin/activate
python exp12_7b.zip --check && python exp12_7b.zip
\`\`\`

预检只检查平台、文件、哈希、编译器命令和可用空间。包解析、安装、CUDA 和引擎调用发生在后台。启动后复制打印的 tail -f 命令查看日志，Ctrl+C 只停止日志查看。每次执行正式启动命令都会创建独立输出目录。查看最新任务无需重复安装。

\`\`\`bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp12_7b.zip --status
\`\`\`

复制结果到数据盘根目录，便于下载。旧副本不会被覆盖。

\`\`\`bash
cd /root/autodl-tmp
DIR=$(cat exp12_sgl/latest)
if [ -f "$DIR/exp12_results.zip" ]; then
  cp -n "$DIR/exp12_results.zip" "EXP12_$(basename "$DIR").zip"
fi
\`\`\`

- RUNNING 或 STARTING 表示仍在运行。查看 Stage 行及日志末尾。
- SUCCESS 表示三次引擎运行结束，读写覆盖达标，且两条 CH_A 路径的写入摘要和 64 个输出 token 一致。
- REVIEW 表示有记录需要进一步复核。请保留 exp12_results.zip。
- FAILED 表示未通过。输出目录会尽可能生成 exp12_diagnostics.zip，内含阶段和异常摘要，不打包安装日志。保留 exp12.log，提供末尾异常信息时先检查是否含有私人路径或凭据。失败后可重新执行，复用新环境与已下载缓存，实验会从原生对照阶段重新验证。

若 PyPI 连通性不佳，可主动选择清华 PyPI 镜像重新执行。镜像仅替换 Python 包索引，NVIDIA 组件仍从 NVIDIA 下载。

\`\`\`bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp12_7b.zip --index https://pypi.tuna.tsinghua.edu.cn/simple
\`\`\`

## 环境和存储

- 使用数据盘 exp12_sgl/runtime/venv。指定 SGLang 0.5.4.post3、PyTorch 2.8.0、Transformers 4.57.1。依赖由 uv 在新环境解析，默认 PyPI 限制发布时间到 2026-01-20，镜像不设此限制。没有完整依赖锁，安装结果以 environment.json 为准。
- 安装缓存默认在 ~/.cache/int8kv-exp12，通常占用系统盘。虚拟环境与运行目录在数据盘。安装前建议为每个位置预留十余 GiB 的余量。不要在本轮安装过程中另开大型下载。
- 优先使用检测到的 /usr/local/cuda-12.8。否则尝试在数据盘安装 NVIDIA 12.8.1 的 nvcc、cudart 和 CCCL 组件，核对预置 SHA256。只影响实验子进程。NVIDIA 下载不可用时会尝试预编译及 Triton 路径，若仍需 nvcc 则会明确报错。不会替换驱动、系统 CUDA 或原环境。SGLang 主 wheel 同样核对预置 SHA256。
- 只加载原有本地权重。使用 EXP05 的 scales_64.pt 及 EXP09 原始 rows.json，也可以从数据盘根目录的 EXP09_results.zip 读取旧题。使用 --source 和 --model 可指定其他路径。找不到 EXP11 目录也不影响运行。
- 默认不启动外部 HTTP 服务。使用独立的 Python 进程运行原生、reference 和 int8 引擎，进程退出后释放模型。缓存适配只在后两次实验的进程内生效，不改写安装目录的 SGLang 源码。TP=1，页面大小为 1，关闭 CUDA Graph、跨请求前缀复用及重叠调度。数据池上限 2048 个 token，实际槽数以事件记录为准。

## 验证边界

原生引擎先对本地 7B 模型做 8 token 启动测试。两个 CH_A 引擎在 EXP09 的前四道题上分别独立生成 16 个 token。对照先量化再恢复 BF16 后保存。INT8 组以 torch.int8 写入 SGLang MHATokenToKVPool，在读取当前层时反量化为临时 BF16 供 Triton 计算。通过事件核查 28 层存储 dtype、有效槽位读回、生成 token 和按层写入摘要。若运行时版本改变接口、跳过缓存钩子或少了必要的读写证据，程序会报错。不能根据进程成功启动就认定已接入。

这是小规模离线正确性测试。哈希计算会向 CPU 拷贝数据，当前层读回会产生临时缓冲，本轮不用于吞吐、峰值显存或准确率比较。尚未接入 EXP10 的整数 QK 和 PV 计算。

## 版本来源

- https://pypi.org/project/sglang/0.5.4.post3/
- https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json
- https://docs.sglang.io/docs/basic_usage/offline_engine_api
