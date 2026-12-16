# EXP11 · CH_A 分页 INT8 KV 缓存

使用 AutoDL 的原环境。将 ZIP 放到 /root/autodl-tmp，无需解压、联网、升级依赖或重新校准。

```bash
cd /root/autodl-tmp
source venv-int8kv/bin/activate
python exp11_7b.zip --check && python exp11_7b.zip
```

预检校验 EXP09 的 rows.json 和 EXP05 的 scales_64.pt 哈希，确认模型配置文件存在。可从原始 EXP09 目录或数据盘根目录的 EXP09_results.zip 读取。若路径变化，请传 --source 和 --model。SGLang metadata 为 None 不影响运行。本轮不安装、不改写也不启动 SGLang，只将已有版本和已发现的缓存、注意力方法参数名称写入 sglang_info.json，为后续接入做准备。

程序在 EXP05 下新建独立目录，启动时打印日志路径。可用 tail -f 查看，按 Ctrl+C 只退出查看。重新连接后执行

```bash
cd /root/autodl-tmp
./venv-int8kv/bin/python exp11_7b.zip --status
```

- SUCCESS 表示程序运行完成且两个 CH_A 路径逐位置 logits 完全相等、最终还原的 K 和 V 哈希匹配。
- REVIEW 表示已保留结果但两个路径存在差异。请上传 exp11_results.zip，先核查逐层摘要与最大差值。浮点执行路径变化也可能影响结果。
- FAILED 表示程序出错，请保留 exp11.log 末尾的完整异常。此时不一定有结果包。
- 每次运行创建独立目录，不覆盖旧结果。支持 --quick --foreground 进行两题八步试跑。正式版默认 16 题各 48 步。没有断点续跑。

## 计算流程

从 EXP09 每隔八题取一条，与 EXP10 对齐。两条路径各进行一次完整提示预填充，随后逐个送入历史 BF16 输出的前 48 个 token。对比 16 个预填充末位置与 768 个解码位置的模型 logits。两条路径在进入 SDPA 之前都把 K 和 V 变为连续布局，避免因张量布局而改变归约顺序。

1. 参照路径使用 EXP09 的 CH_A，在写入时量化并马上还原，BF16 DynamicCache 保存历史。
2. 测试路径使用真实 torch.int8 池，布局为 [28,2,物理槽位,4,128]，每页 16 个 token。按页打乱物理位置，按请求顺序还原。每层新写入采用静态通道步长。每步只在读取当前层时还原 BF16，使用浮点 SDPA。没有在缓存内保留 BF16 历史副本。它仍会产生反量化和重排所需临时张量。
3. 每个输入先完成参照路径，保留 CPU 上的模型输出与摘要，再释放参照缓存。测试路径逐层核查末状态，共 896 次 K 或 V 哈希比较。另有 280 次乱序槽位、共享前缀、分支隔离及覆盖写检查。
4. 单独分配 512、2048、8192 槽的 BF16 和 INT8 数据池，记录张量字节数和 CUDA memory_allocated 分配差值。等容量计算额外计入 INT8 的 112 KiB 步长表和两组相同的每槽 8 字节索引。进程总显存还包含权重、临时张量、分配器保留等，不能按池大小推算总显存降幅。

本轮验证存储等价性，未把 EXP10 的 QK 和 PV 量化路径接入模型。不能据此宣称已完成 SGLang 服务接入、端到端提速或任务准确率验证。
