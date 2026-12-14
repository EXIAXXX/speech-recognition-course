# VQ-VAE 与韵律条件语音匿名化

语音识别与合成课程项目 A086。依据 Leang 等人的 *Exploring VQ-VAE with Prosody Parameters for Speaker Anonymization*（SPSC 2024）独立实现。[论文主页](https://www.isca-archive.org/spsc_2024/leang24_spsc.html) · [论文 PDF](https://www.isca-archive.org/spsc_2024/leang24_spsc.pdf) · DOI 10.21437/SPSC.2024-21。

成员：孙鼎，1120241810；谭子聪（学号待补）。孙鼎负责系统实现、训练、调试与评测，谭子聪负责调研和资料整理。

## 答辩演示

下载主分支或答辩版源码。首次使用按下方说明安装环境并解压权重。启动网页后点「载入示例」，再点「生成匿名语音」。切换策略可保持样句、种子和伪身份一致。示例来自 LibriSpeech（Panayotov 等，CC BY 4.0，OpenSLR 12），已统一采样率并去直流。浏览器显示单句声纹余弦值及同尺度波形和频谱。

[离线四段试听](docs/delivery/三种策略试听.html) 下载后用浏览器打开。[答辩简报](docs/delivery/A086_语音匿名化现场演示.pptx) · [配对实验](docs/delivery/report.md) · [原始分数与逐句预测](docs/delivery/results/pitch)

同一开发集上，保留音高、随机缩放、匹配目标均值分别认出 11、14、8 人，共 25 人。对应 Whisper 词错率为 25.78%、25.03%、26.28%。目标均值是对论文第三种方案的近似实现。另在 CREMA-D 的 48 条语音上，情绪 UAR 分别为 41.67%、37.50%、35.42%。

研究环境另需归档的开发及测试计划、原始语料、CREMA-D 面板，以及 ECAPA、Whisper、Wav2Vec2 和 SER 缓存。依次执行 python scripts/compare_pitch_systems.py 和 python scripts/score_pitch_systems.py，输出在 artifacts/pitch_comparison_20261214。后者重用已冻结的预留集结果并补算 CTC，CTC 训练与此语料有重叠。

## 当前状态

2026-11-25：训练按用户要求暂停。当前检查点修正分支 step 127384，累计模型更新 307725。已实现本地上传、匿名化、试听及下载，并完成 25 人开发集评测。模型含显式 F0 谐波激励扩展，训练规模和原论文不同，不能称为精确复现或已达到满分标准。

| 同一开发集条件 | Whisper base.en WER | 固定 ECAPA EER |
|---|---:|---:|
| 原声 | 2.74%（22/803） | 0.00% |
| 原说话人重建 | 16.81%（135/803） | 未计算 |
| 伪说话人及随机 F0 | 25.03%（201/803） | 16.67% |

25 位开发说话人各取一条注册语音与一条不同的测试语音。身份验证含 25 个真实声明和 600 个冒名声明。该诊断说明固定攻击器的身份关联能力下降，不能代表普适匿名保证。冻结后另对 25 位预留身份评测，原声、重建及匿名 WER 为 24.04%、19.44%、28.95%，原声和匿名的固定 ECAPA EER 为 0.00% 和 11.50%。原声和匿名各有一句触及 ASR 长度上限。CREMA-D 的 48 组配对语音上，原声、重建及匿名情绪 UAR 为 41.67%、45.83%、37.50%。

旧云训练实例已释放。CPU 演示已在本机验证，云部署步骤见 [部署说明](docs/delivery/cloud_demo.md)。

## 本机快速启动

在项目根目录 PowerShell 中执行：

```powershell
.\.venv\Scripts\python.exe -m vqanon.demo_server
```

也可双击 `运行匿名化演示.cmd`。打开 http://127.0.0.1:8767/ 。默认读取暂停训练的最新检查点和真实说话人池。上传 0.25–30 秒、≤25 MiB 的 WAV/FLAC，选择保留原始音高、随机缩放或目标均值，处理后试听和下载。来源 speaker ID 已知时填写，便于排除池中同一身份。任意上传的音频没有自动获得隐私或情绪验收。

服务仅绑定本机。按 Ctrl+C 停止网页服务，这不会恢复训练。上传输入在推理完成后删除，输出保存在 `artifacts/local_demo/runs/`，可手动清理。

## 新环境安装

推荐 Python 3.10。CUDA 12.1 对应的 PyTorch 2.4.1 已在 Windows / RTX 4060 Laptop 8 GB 环境验证。下列命令不会自动训练：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -e .
```

无 NVIDIA GPU 时，可将 cu121 源换成 PyTorch 官方 CPU 源，本机实测 6.96 秒输入的匿名化 HTTP 请求约需 18 秒。Linux 使用 `python3.10` 建环境、`.venv/bin/python` 执行同类命令。`requirements-lock.txt` 是历史 Windows 环境快照，勿直接当作跨平台清单。ASR 评估另需安装 `requirements-evaluator.txt`。

下载课程仓库后应先按下一节放置权重，再用显式指定 checkpoint 和 pool 的命令启动页面。

## 权重与离线使用

**推理权重**：[在课程仓库的 Release 下载 inference_weights_local.zip](https://github.com/EXIAXXX/speech-recognition-course/releases/tag/a086-course)。压缩包 SHA256 为 4a526b361150127a8df643f1cec59167c6d63bc6ee7b454d56caecd4c39fb285。 本地已导出 `artifacts/submission_weights_20261125/`，包含 `model.pt`、`speaker_pool.pt`、固定版本 ECAPA 和 SHA256 清单。该目录不进入 Git。推理导出不支持续训，继续训练应保留原始完整检查点。

在另一台电脑解压权重到 `weights/`，将其中 `ecapa/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/` 复制到项目 `data/models/ecapa/` 下同名版本目录，然后运行：

```powershell
.\.venv\Scripts\python.exe -m vqanon.demo_server --checkpoint weights/model.pt --pool weights/speaker_pool.pt
```

该模式不依赖本机训练目录。只加载可信且 SHA256 符合清单的权重。ECAPA 上游为 `speechbrain/spkrec-ecapa-voxceleb`，revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`，代码在加载前核验其固定文件。公开发布前仍需核对上游许可及说话人表示的再分发条件。

单文件匿名化：

```powershell
.\.venv\Scripts\python.exe -m vqanon.cli infer --input example.wav --checkpoint weights/model.pt --pool weights/speaker_pool.pt --f0-strategy random --seed 42 --device auto --output artifacts/example_anonymous.wav
```

省略 `--pool` 并使用 `--f0-strategy original` 得到原说话人重建，不能当匿名化结果。当前协议整句两侧各补 32 帧，再裁回有效区；帧尾不足 160 样本的余量记录在 JSON 中。页面、CLI 与本次开发评测使用同一协议。

## 数据和方法边界

使用 LibriSpeech train-clean-100 的固定、说话人互斥划分。训练池 201 人、22721 条、约 80.33 小时；开发与最终测试说话人各 25 人。这是内部划分，不是官方 dev-clean。池向量来自训练侧每人 4 条录音的均值，共 804 条，不能误写成使用了全部 80 小时构池。

内容编码器采用 `paper_figure1_v2` 的 768 通道布局，VQ 为 1024×256；log F0 与归一化能量经 Bi-GRU 编码；冻结 ECAPA 输出 192 维身份条件；条件 HiFi-GAN 合成波形。伪说话人从欧氏距离最远的 200 人中随机取 100 人求均值，随机 F0 因子为 0.8–1.2。来源身份未知且可能存在于池中时，无法保证按标签排除身份。

当前模型额外包含相位对齐的 8 谐波 F0 激励，训练历史含 EMA 码本、上下文裁剪及辅助监督等独立实现选择。训练规模小于论文约 602.5 小时的设置。详见 [报告](docs/delivery/report.md) 和 [结构审计](docs/encoder_audit_20261026.md)。相同主网络尺寸不代表实验结果等效。

曾在训练源音频中发现 60 Hz 污染，仅修正固定筛查命中的 68 条训练缓存，原始音频与旧缓存保留。开发评测未按结果挑选或修补音频，合成输出没有额外降噪。

## 复现实验与测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluator.txt
.\.venv\Scripts\python.exe -m pytest tests/test_core.py tests/test_inference_checkpoint.py tests/test_demo_server.py tests/test_coverage_inference.py tests/test_emotion_metrics.py tests/test_eer_dev.py -q
```

本次评测依赖固定开发 CSV、评测模型缓存及原始完整检查点，属于带数据的研究工作流，不能仅凭源码运行：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_anonymization_dev_20261125.py
.\.venv\Scripts\python.exe scripts/evaluate_reconstruction_control_20261125.py
.\.venv\Scripts\python.exe scripts/build_evaluation_cases_20261125.py
```

脚本拒绝覆盖已有结果。重新运行须设置新的输出目录，保持 manifest、seed 与模型哈希。正式结果目录 `artifacts/anonymization_dev_20261125_002/` 含 plan、exports、逐句 ASR、全部 ASV 分数、音高轨迹、同尺度图及 `cases.html` 试听。较早 `_001` 的边缘填充不同，仅保留为历史诊断，正式材料引用 `_002`。

情绪评估格式与命令见 [说明](docs/delivery/emotion_evaluation.md)。计算器只能汇总真实 SER 预测，不能凭空产生情绪结果。

## 交付材料

- [交付入口与待办](docs/delivery/START_HERE.md)
- [课程报告正文](docs/delivery/report.md)
- [9 分钟汇报稿](docs/delivery/presentation_9min.md)
- [答辩与贡献填写](docs/delivery/defense_and_contributions.md)
- [课程要求逐项检查](docs/delivery/acceptance_checklist.md)

正式 Word 报告见 [课程项目报告](docs/delivery/A086_课程项目报告.docx)。四页现场演示辅助 PPT 已生成并逐页检查；现场网页和音频仍是演示重点。[课程仓库](https://github.com/EXIAXXX/speech-recognition-course) 已公开。历史 README 保存在 `docs/archive/README_before_delivery_20261125.md`。旧计划反映当时状态，最新状态以本 README 与本次结果为准。

最终测试与重建控制在带训练数据的项目环境分别运行上述两个 evaluate 脚本并添加 --split test。冻结评测保留全部 25 条试句，结果位于 artifacts/anonymization_final_20261213。情绪标注和模型版本见 [UAR 说明](docs/delivery/emotion_evaluation.md)。

试听案例可从同一个 Release 下载 listening_cases.zip，解压后打开 cases.html。在仓库 docs/delivery/results/ 可查看配对评测摘要和情绪逐句预测。
