# 激励相位一致性修正与对照（2026-11-02）

状态：两组固定训练与检查完成。原音质验收未通过。最终测试集未读，没有云支出。

前轮新增激励1500步终点：train8 WER13.72%，旧dev2 WER32.86%；前两条训练录音音高相关/起伏均未过筛，dev32未评估。模型增益关闭、加倍和4倍实验只用于定位，没有向用户发布增益试听，也没有按其分数选择部署版本。

冻结路径检查发现：关闭激励使两条训练样本波形分别变化约22%和38%，说明新增通道确有贡献；但是原100Hz模式仍强。此前切片激励每次从0积分，同一位置切片/整句相对波形差45.16%/68.54%。这是相位重置造成的已知实现差异，不能单独证明全部音质失败原因。完整证据见`harmonic_path_diagnosis_001/report.json`。

修正只改变训练片段的激励相位原点：由该录音片段之前的输入F0积分给出（模1周期），从原输入条件计算，不从原音波形或相位提取。训练内部携带第3路相位原点，BiGRU仍仅接受原logF0/能量2路。整句推理仍只需Mel、原2路韵律和说话人向量。激励结构、参数量和原损失不变，没有增加原音/频谱旁路或输出滤波。该分支仍是明确披露的原论文结构扩展。

从同一4450累计更新终点开始，重置相位对照与整句相位候选各固定新增1500更新，到5950累计更新；16条训练录音相同，新增100次完整遍历，采样/优化器/EMA/AMP/RNG初始状态相同。保留前史账本，新步数不冒充新数据覆盖。每100新增步保存。不挑中途音频/检查点。终点先做train8与旧dev2；至少一组训练门槛通过后才做同dev32。人工自然度和正式匿名化评测尚未完成。

20项相关检查通过。GPU集成检查比较实际整句和切片中央波形；另外两种分支都验证保存/重载后两步权重、指标、优化器、AMP、采样及覆盖一致。真实测量见`aligned_excitation_safety_001/report.json`。原父模型和所有失败日志保留。

网页：http://127.0.0.1:8766/ 。进程退出后恢复：`.\.venv\Scripts\python.exe scripts/run_aligned_excitation_pair.py --resume`。

报告：{"complete": true, "reports": {"phase_reset_control": {"decision": "memorization_gate_failed", "panels": {"train_probe": {"utterances": 8, "scored_utterances": 8, "unscored_utterances": 0, "reference_words": 226, "errors": 12, "wer": 0.05309734513274336, "scored_reference_words": 226, "scored_errors": 12, "completed_only_wer": 0.05309734513274336}, "fresh_dev": {"utterances": 0, "scored_utterances": 0, "unscored_utterances": 0, "reference_words": 0, "errors": 0, "wer": null, "scored_reference_words": 0, "scored_errors": 0, "completed_only_wer": null}, "old_dev_regression": {"utterances": 2, "scored_utterances": 2, "unscored_utterances": 0, "reference_words": 70, "errors": 28, "wer": 0.4, "scored_reference_words": 70, "scored_errors": 28, "completed_only_wer": 0.4}}, "failures": ["train1 pitch correlation", "train1 pitch range", "train2 pitch correlation", "train2 pitch range"]}, "utterance_phase_candidate": {"decision": "memorization_gate_failed", "panels": {"train_probe": {"utterances": 8, "scored_utterances": 8, "unscored_utterances": 0, "reference_words": 226, "errors": 13, "wer": 0.05752212389380531, "scored_reference_words": 226, "scored_errors": 13, "completed_only_wer": 0.05752212389380531}, "fresh_dev": {"utterances": 0, "scored_utterances": 0, "unscored_utterances": 0, "reference_words": 0, "errors": 0, "wer": null, "scored_reference_words": 0, "scored_errors": 0, "completed_only_wer": null}, "old_dev_regression": {"utterances": 2, "scored_utterances": 2, "unscored_utterances": 0, "reference_words": 70, "errors": 40, "wer": 0.5714285714285714, "scored_reference_words": 70, "scored_errors": 40, "completed_only_wer": 0.5714285714285714}}, "failures": ["train1 pitch correlation", "train1 pitch range", "train2 pitch correlation", "train2 pitch range"]}}, "decision": "both_phase_fit_gates_failed", "dev32_evaluated": false, "quality_accepted": false, "test_opened": false, "cloud_used": false, "parent_unchanged": true}
