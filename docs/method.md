# 方法与复现边界

**2026-10-26结构审计更正：**下面的旧实现记录不能解释为严格复现了论文图1。旧编码器在最后四个残差块之前投影到256维，且这些块使用3×1/1×1卷积；图1明确画为768通道的1×1/1×1残差块。新`model.encoder_layout=paper_figure1_v2`在768通道完成四块后投影到正文所述256维。最终投影位置没有在图中明确画出，仍是独立实现选择；前端/下采样后的跳连也按图重新实现。旧布局默认保留，保证历史权重严格加载；新布局不能冒用旧权重恢复。详见`docs/encoder_audit_20261026.md`。

来源：SPSC 2024 原论文 §3–§4, https://www.isca-archive.org/spsc_2024/leang24_spsc.pdf 。这是独立实现，未获取作者代码或训练权重。

## 原文与当前实现

| 模块 | 原文明确信息 | 当前实现 |
|---|---|---|
| 输入 | 80 维 Mel，25 ms 窗，10 ms 帧移，FFT 1024 | 16 kHz；400/160/1024；80 Mel |
| 内容编码 | 两个前端卷积，768 通道，kernel3 stride1；kernel4 stride2 下采样；残差块；输出256维 | `paper` 保留这些尺寸；两块768维残差、1x1投影、四块256维残差；块内细节为实现选择 |
| VQ | 1024 个256维码字 | `paper` 1024×256；直通估计，codebook+commitment loss |
| 韵律 | pYAAPT F0、频谱能量；log F0，能量按均值归一化；Bi-GRU hidden128 | 同类输入；双向输出256维；无声F0置0 |
| 说话人 | 预训练ECAPA-TDNN | SpeechBrain 192维 ECAPA；冻结、离线提取 |
| 伪说话人 | 最远200个中随机100个x-vector求均值，距离为欧氏距离 | 说话人内均值构池，再按原机制选择；记录seed与选择ID |
| 解码 | HiFi-GAN；内容上采样回100Hz；韵律为局部条件，说话人为全局条件 | 内容nearest上采样，与韵律拼接；说话人1x1投影加到生成器第一层，细节为实现选择 |
| 波形上采样 | 因子10、4、4；kernel20、8、8 | 一致，乘积160，对应16 kHz/100Hz |
| 判别器 | MPD周期3/5/7；MSD | 六个分支：3个周期+3个尺度；通道/归一化细节见下文 |
| 优化器 | AdamW, lr2e-4, betas0.8/0.99, 每epoch乘0.999 | 相同基本参数；epoch按实际已见片段数/数据条数定义 |
| 训练规模 | 约602.5h，batch128，150epochs | 第一阶段未按此规模训练；batch1，0.64s片段，命令行步数控制 |

## 必须透明披露的选择

- Mel 使用 librosa Slaney 滤波器，对幅度谱取自然对数；原文未详述滤波器规范和log公式。
- STFT `center=True`、常数补零；输出取 `floor(samples/160)` 帧，与波形长度严格对应。pYAAPT 的25ms窗中心以最近邻对齐到100Hz网格，未把无声段插值成有声。整句末尾不足一个hop的样本不会进入合成，推理报告记录丢弃数。
- 基线韵律用有声帧 `ln(F0)`，无声帧为0；能量用每帧幅度谱RMS除以全句平均值。原文对log归一化与能量定义不够详细，这些属于当前明确约定。
- System 3 用所选100个伪说话人的有声F0均值作为目标，以目标均值/来源均值缩放有声F0，保留相对轮廓。原文关于“最不相似100人”和“归一化”的描述不完全充分，不能声称公式与作者代码一致。
- HiFi-GAN 解码器采用多感受野残差块（kernel3/7/11，dilation1/3/5），三次上采样；初始通道512。原文未给出完整生成器配置。
- MPD保留3/5/7；MSD为三尺度卷积。当前所有判别器使用weight normalization，第一尺度没有切换spectral normalization；具体通道、padding等不能视为作者原实现。
- GAN采用LSGAN损失、特征匹配L1、Mel L1、VQ损失；Mel权重45、特征匹配权重2、commitment系数0.25；原文没有充分说明所有损失公式与权重。
- 重建预热只训练生成器，暂不启用判别器。`train --mode gan`启用六个分支；默认以原说话人条件训练重建，推理再替换身份和F0。
- `debug` 是较小模型，目标是检查尺寸、梯度、存取与运行流程，不能把它的效果代表论文参数模型。
- 梯度累积、混合精度、短切片和小批量需要记录，不能宣称与原论文batch128等价。
- AMP检测到梯度溢出时，两个优化器均不更新，减小失败分支的loss scale并重试；只有成功更新才计入step。重试耗时计入后续成功更新的耗时，并保存overflow_events.json；float32出现非有限梯度则直接失败。
- `reconstruction_steps` 在配置中记录推荐预热步数，当前由用户分两次命令显式执行重建和GAN，不会自动切换模式。

## 第一阶段不做的科学结论

单条语音过拟合不验证内容/身份解耦；低训练Mel损失不代表未知说话人重建效果；更低余弦相似度不等于完整ASV EER；F0曲线相似不等于情绪UAR。短程输出可能是噪声，必须先排除编码失控与数值错误，不能盲目增加训练步数；之后完成独立测试。

## 2026-10-25 重建稳定性修订

`paper_stable.yaml` 保留 `paper` 的主要网络维度，另有以下明确偏差：逐帧256维内容特征在FP32中做无仿射LayerNorm；用最多8条训练语音（每条最多3000帧）的编码初始化码本，样本不足时重复采样并加1%标准差扰动；前200次更新暂停内容卷积编码器，之后其学习率为基础值的0.05倍，码本为5倍；commitment beta从0.25改为1，额外VQ loss权重10；四组参数分别裁剪梯度范数到10。单条语音诊断不做逐条目epoch衰减（lr_decay=1），不是原文的150epochs训练计划。

直通计算改成 `code.detach() + (encoded.float() - encoded.detach().float())`，以避免FP16中大编码数减法吞掉小码字。这个修正不改变最近邻量化的意图，也不缩小模型。新模型不会把解码器梯度直接传给码本；码本通过VQ loss更新。

默认新增数值保护：VQ loss>1000或编码RMS>30停止；稳定配置更严格，为10和2。阈值只抓明显失控，不是论文质量标准。活跃码数量只用于诊断，不要求单条音频用满1024码；0.64秒片段最多32个编码时刻，不能与整句的活跃码数直接比较。完整实验记录见 `stability_fix.md`。

## 嗡声诊断实验（v3，非正式复现结论）

`paper_spectral.yaml` 从已训练的v2检查点继续，内容编码器与码本暂时冻结，学习率1e-4。新增波形MR-STFT损失：32/64/128 ms窗，FFT/hop/window分别512/128/512、1024/256/1024、2048/256/2048；每个尺度的相对幅度谱范数误差与对数幅度L1求和，再跨尺度平均，权重10。每例参考幅度谱范数下限1.0，避免静音除以极小数。STFT、幅度和损失均为FP32，不改变原输入的25 ms Mel设置。没有给输出加去噪滤波器或替换声码器。

对照 `paper_spectral_control.yaml` 只将该权重改为0，两组各从同一步2000独立继续1000次成功更新。AMP重试数不同会改变随机切片序列，因此不是逐比特配对或统计显著性实验。冻结内容的目的是定位波形问题，不能把这个阶段单独当作完整VQ-VAE训练。

诊断发现：v3的细频谱和部分音高匹配改善，但100Hz网格周期成分仍高于原音，±20%输入F0变化几乎不改变输出音高。不能宣称韵律控制、可懂度或论文中的解耦已经通过。详情见 `buzz_fix.md`。

后续需要保留独立测试集、建立满足协议的speaker pool、选择固定ASV/ASR/SER评测器，明确攻击者是否适应匿名语音；再与原文表2–4比较。三个指标方向分别为EER↑、WER↓、UAR↑。
# 2026-10-26 EMA stabilization follow-up

The independent `paper_audited_ema.yaml` variant replaces gradient-based codebook
regression with decay-.9 EMA centroids and retains the .25 commitment term.
It aggregates microbatches and updates only after successful optimizer steps;
evaluation freezes centroids. No dead-code resets are used. This deviation and
the finite stability/ASR protocol are detailed in `audited_reconstruction_ema.md`.
Passing stability does not establish intelligible or anonymous speech.

