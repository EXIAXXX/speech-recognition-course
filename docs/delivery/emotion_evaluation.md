# 情绪保留评测

使用 CREMA-D 固定版本 1658cd342dff90010aa843eaeebd53610a08b1dc，采用 summaryTable.csv 中 VoiceVote 单一多数标签。数据按 ODbL 1.0 提供，单项内容许可为 DbCL 1.0。源作者 Cao 等，原声和演员音频未纳入公开源码包。[数据、许可与标注说明](https://github.com/CheyneyComputerScience/CREMA-D)

SER 采用 superb/wav2vec2-base-superb-er，固定版本 441a7599c3b22107314dcbd9166621c5c83f2cc5，模型卡注明 Apache-2.0。分类器在 IEMOCAP 上训练。本次在 CREMA-D 上直接推理，按演员和类别固定抽样，使用音频人工票，不使用文件名中的表演意图代替听感。同一批 48 条录音按原声、重建和匿名逐条配对。模型从固定权重严格加载，两个权重归一化参数名按 PyTorch 版本映射。[分类器与训练说明](https://huggingface.co/superb/wav2vec2-base-superb-er)

| UAR | 原声 | 重建 | 匿名 |
|---|---:|---:|---:|
| 12 人、每人每类一句 | 41.67% | 45.83% | 37.50% |

每类 12 句，按中性、高兴、愤怒、悲伤排序，原声正确数为 2、1、12、5，重建为 4、3、12、3，匿名为 2、8、8、0。每句的标签及预测见 artifacts/ser_cremad_frozen_20261213 下的三个 CSV。使用 vqanon.emotion_metrics 复算各类召回率并宏平均。跨语料原声基线较低。原论文在 IEMOCAP 上报告 UAR，当前实验为本项目独立补充。

在项目环境安装 requirements-evaluator.txt 后执行 python scripts/prepare_cremad_evaluation.py，生成带内容哈希的固定清单。将上述 SER 版本的 config.json、preprocessor_config.json、pytorch_model.bin 放到 data/models/superb_er/版本号/，准备 artifacts/submission_weights_20261125 后执行 python scripts/evaluate_cremad_uar.py。评测脚本验证固定权重和音频 SHA256，不覆盖完成结果。
