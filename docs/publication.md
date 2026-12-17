# 数据清理与双哈希校验

[返回首页](../README.md) · [验证模块与数据](evidence.md) · [检查工具](../tools/check_public.py)

## 保留范围

- 25 组结果按模块归档，其中 17 组使用 ZIP，8 组采用逐文件可读格式。保留题号、模型输出、实验配置中的算法参数、各轮时长、CUDA 计时、得分、失败项及验证状态。EXP23 同时提供可直接阅读的 160 条计时。
- 移除运行环境快照、工具链探测、运行时接口转储、主机日志、安装记录、设备可用空间、路径、进程编号和对象地址。事件文件名及归档时间已标准化。保留实际测量的缓存字节数、工作进程显存用量以及支持结论的硬件与软件适用范围。
- 清理会改变文件字节。EXP28 包内完成清单按清理后的文件重算。公开包与原始输入包的 SHA-256 分列在下表，原包哈希用于持有原文件者核对。仓库不附未清理版本。
- 实验程序使用通用的工作目录和校准目录。tools/snapshots.json 分开记录原始程序的签名与公开重建包的签名。离线校验只跳过已移除的机器运行信息。运行时检查所需依赖、缓存接口和算子结果，不再发布机器快照或依赖安装目录的源码指纹。保留的显存采样是实验对照的测量值，不含进程标识。

## 明文记录
EXP05、10、12、14 正序、15、16、22、23 按实验问题展开存放。表中对应的公开哈希取自各目录下的 SHA256SUMS.txt。用该清单可逐项验证文件。公开版移除了安装记录、运行阶段日志与重复的程序签名，原始程序签名另见快照清单。

- EXP05 第七条提示词为合成检索输入。run.json 记录生成函数、100 条记录、种子 0 与全文校验值，离线复核会重新生成并比较。EXP28 的检索目标及干扰项同样由固定随机种子构造。
- 同组各模式的引擎参数经逐项比对一致后，在 engine_parameters.json 保存一份，仅含算法开关、形状、精度与随机种子。带 live 的数据记录逐层数值误差或槽位校验。
- EXP12 两条路径各保留 5,377 条缓存事件。CSV 按原顺序保存层号、序号、读写类别、槽位及校验摘要。该次原程序先打包后写最终状态，包内状态仍为 RUNNING，验证结论见 summary.json。
- EXP10 中的 sensitivity.json 和 sensitivity.txt 为截断上限敏感性分析，给出四种策略的 GSM8K 错题编号、分数和配对检验。补跑未全部通过前缀与结束条件，主结论沿用首轮得分。
- EXP22、23 记录的 REVIEW 状态保留在实验说明和离线验证中。复核工具使用同组共有的参数还原各模式配置，再用原汇总逻辑复算。

## 结果包校验值

| 文件 | 原始输入 SHA-256 | 公开 ZIP 或目录清单 SHA-256 |
|---|---|---|
| [EXP24_results.zip](../modules/capacity/raw/EXP24_results.zip) | `bf253f2aacbd24278be6f38f91fd73be1aa53af5db216d778b46a796e1f00a6a` | `ec08dd05e442ea62296a3e12a4597979d89d3bab29390dd6108c576456432ad2` |
| [EXP25_results.zip](../modules/capacity/raw/EXP25_results.zip) | `c458ae7849fc5bc1fe967776d245415e9454c6d72837c96b9f356eab42c88353` | `755eb37267f2078f6d24457f183d90d9b3be8ba0ee8965d8d3489fddb279bd15` |
| [EXP28_results.zip](../modules/decode/raw/EXP28_results.zip) | `8372677ca60ad837da9bd7a1a5003af15b2122454742354aacba3f1a05f718af` | `dfe3791e3113970886bb4d497eea2264abd726ed77ed977171a09e35c9c2d0be` |
| [EXP27_results.zip](../modules/decode/raw/EXP27_results.zip) | `27cbfd00259a40e463d1dc2ececb13090c45067566abff7363533757c5108ff4` | `12561ad35eba21048942d9b8315fd62186bcd92635f725cb38df075c1979d8ae` |
| [EXP22 明文记录](../modules/decode/raw/dispatch_crossover/) | `3ec1e8e579779cde1a28ffee7a37244906270a996284db6f665e446ea3bcfaf2` | `0984683e519a367407b8d750dba6da46e5a4834b7fa05910de5418edaa8f9d6e` |
| [EXP23 明文记录](../modules/decode/raw/length_sweep/) | `0f2ca36d5a4e87851af48ab13de0005a617af61c86813d4c78995897e480ea83` | `7b06370f8e097dc60e00c65023505b074cfcf607382ee6cb9edb6e8138076f20` |
| [EXP21_results.zip](../modules/decode/raw/EXP21_results.zip) | `7acde6dba718ccd6df5b72c36212de289729a227591f130401e552d5963ab500` | `50dc8c107501ceec1b1f47c589b1804c30aa6e0fe6442c6146a098f0d4a33740` |
| [EXP20_results.zip](../modules/decode/raw/EXP20_results.zip) | `936929d4942be4877f8a0135c1a8f047621f2fdb46238e69a147517efd3f9e99` | `20749a10a76af41c0bdc213739434732914705957abba8ceaa64fe821b528b82` |
| [EXP13_results.zip](../modules/decode/raw/EXP13_results.zip) | `1507c729baa2397d97d68721eaca815a0f3811a41c0266a9c8d45f0fe6c6e95e` | `ad10258baa6030889734dc518cfc7b48a3141c469f4b2c836c8a4fcc5a0f8e06` |
| [EXP26_results.zip](../modules/quality/raw/EXP26_results.zip) | `157e4fe6697c14c6d28896853c8f4e4bbd250fe58a435bd2a361bb2243f30104` | `cf27a586915aceb484778f5e5e8aad0024d9c85d33c578681b561f04bb9513d9` |
| [HumanEval_results.zip](../modules/quality/raw/HumanEval_results.zip) | `9f69e2d820b5aa08f0355a02326eb5e4587e5604542ce46408f76a0518f7fa81` | `8cac5832bd6d0a2c69ab86e004fad09f15f07008a93b8d770f0bd2d81ddca97d` |
| [EXP09_results.zip](../modules/quality/raw/EXP09_results.zip) | `652ad480c31758009d192a390f76e3dfeae8c1f07b6f88ea8799a93b49168072` | `9237244a29006d87b8f9ce8e42562825a9cb2bec2c6a43a799fa5cf7e46237fc` |
| [EXP19_results.zip](../modules/quality/raw/EXP19_results.zip) | `55224bfe7c7dd5a51d6df93e32569c46af815c51d5fa0b014a2c7812b6eef2c2` | `a6f324db8eaa28ddf1b272ea87576397b26f16c7eb9c6abbff71f23addce261a` |
| [EXP06_results.zip](../modules/quality/raw/EXP06_results.zip) | `db0af3babf8c5ccdc06e900440291540b5249e8e0714a5dffda8037a6471e1c6` | `198449e9972da36328210dbd8636cbe3001758ff9b0d7c12f85e0aabb5a08242` |
| [EXP17b_results.zip](../modules/attention/raw/EXP17b_results.zip) | `6574b90f64a478a8ec6b936ed2310ecf8ec28918b7dabfcd2f170a09870ff768` | `2c6ae24c79716bb5db32a3d218a617c05be22739397bed80c8fe38d020534ad2` |
| [EXP18_results.zip](../modules/attention/raw/EXP18_results.zip) | `ec7e6e442015939cca5b639eb5906ac6ce1790db9eb67259069175030320dd3c` | `8b2cbb2405b5be03ce43c9065226e022c7c4385855c914ca5ec9cb29a898ef19` |
| [EXP11_results.zip](../modules/storage/raw/EXP11_results.zip) | `f560d97feccd23a5ed47cb5dec98a82e5f662bf284cc2d12d97db73a13ca12b4` | `6278d6989b21dfde78e209b7608a533d8b802b7ee99c67379a3779e19b9f0bbe` |
| [EXP12 明文记录](../modules/storage/raw/sglang_adapter/) | `0c8fafc26049dfe25201be83f77a88465e507012c13c486f4c4d73ddba255cdf` | `c5b5ef5b8d2bb7a4cd47c5726e0a01ef7e38481414191411ab120922e23406ef` |
| [EXP14 明文记录](../modules/storage/raw/triton_io/) | `ab20d73536adda30b354f5d74693d2a30b0edbf63c150f284bb6f65ef1dd4ac1` | `41defa358e75da5456a2ba604dc744ac5bbc6de0be1e5386dd77dfcca5e20fd1` |
| [EXP14_reverse_results.zip](../modules/storage/raw/EXP14_reverse_results.zip) | `ad201187c2e85cc736d8997033e517d8e7b611b432a0b22fb8b03ed634358ccc` | `a160f766008de89be0b2dc2c19ef76598c9e6c1b5c77cf3c012c0b8b5291e3c5` |
| [EXP15 明文记录](../modules/storage/raw/indexed_read/) | `559871933f2ad75a6c216fef5ac83ff92913896cee9784d44e1955764da6b402` | `0147c6eadfe665d09958af93dd66b2733b3f957098411fbbb5f6b07a75528527` |
| [EXP16 明文记录](../modules/storage/raw/buffer_reuse/) | `93ea49a0b3b8cbec0a430dbca780608de5a54c402529ee730b0108e8ee57fa48` | `0a508b1689f266b34027089123782614cf430d42d271aae73073ba9b4db49d6b` |
| [EXP08_results.zip](../modules/quantization/raw/EXP08_results.zip) | `140016836569ddd31e902acf263dbbec45d136182f629353689f397f9d3c6338` | `c062f10114772adb1d948d77c3aa144eee294fb6bcdb4bcb75c199b7bdaffa1d` |
| [EXP10 明文记录](../modules/quantization/raw/operator_ab/) | `2bb421d84dd17598c711748dacd5fc2ace790fcc870585cf8888dd43df1afbb5` | `a0840d14a0860b981b51c3df5eb6c3fd2b7f037afec8dacc3e29922c2f6b3259` |
| [EXP05 明文记录](../modules/quantization/raw/calibration/) | `03641080b612829d8f55a0c32ecd964ce80f7e409ce9f2d173cad5cf145b51d2` | `1487ef287dc3e7e11b10cf6e45179ef6044831f9b7c9e4525bdadaa091de8332` |
