# 下一阶段研究计划：从“完整观测 VIL 预测”转向“部分观测下的多模态世界模型”

更新日期：2026-12-18。本文记录讨论后的方向调整，供上游审查和下一阶段实验使用；
已有结果见 [RESULTS.md](RESULTS.md)，详细实现记录见各 Milestone 计划和
`VALIDATION.md`。

上游后续给出的 P0–P5 具体要求与当前实现状态见
[P0_P5_PLAN.md](P0_P5_PLAN.md)。
P0 的首轮结果见 [P0_RESULTS.md](P0_RESULTS.md)。
P0.4 exact regional probability / spatial-dependence results 见
[P0_4_RESULTS.md](P0_4_RESULTS.md)。
研究主线“不确定性表示 vs 观测更新”见
[RESEARCH_VISION.md](RESEARCH_VISION.md)。
P1/P1.5/P1.6 执行计划与状态见 [P1_P1_5_PLAN.md](P1_P1_5_PLAN.md)。
P1 初始 A2 结果见 [P1_RESULTS.md](P1_RESULTS.md)。

## 1. 当前事实与判断

- 工程链路（数据、模型、训练/恢复、概率评估、消融）已经实现，当前 91 个
  pytest 通过。
- 2018 random train / 2019 storm val 的 staged pilot 中：
  - Stage A（确定性多模态）点预测最好；
  - Stage B/C（Local/Hierarchical Gaussian）没有超过 Stage A 的点预测；
  - Stage C 的概率评分优于 Stage B，但 C-no-loading 与 C 的结果混合；
  - Stage C 的 global KL 很小，global factor 接近 prior；MC evaluator 中
    latent-induced variance 仅约 2–4e-5，而 decoder conditional variance 约
    6e-3，总不确定性主要来自 decoder。
- 现有 B/C checkpoint 在旧的单样本 validation 下训练并 early-stop；新的
  `training.val_mc_samples` 已实现，但尚未重新训练 B/C。
- 没有外部强 baseline（Earthformer/ConvLSTM/SimVP 等）的同任务结果；
  **A2（确定性 latent + Gaussian decoder）尚未实现**。
- 这些结果不能证明“Hierarchical Global Mist 有效”，也不能证明它无效；
  它们说明：**完整输入下的 VIL 未来预测，并不迫使模型使用 global/local latent**。

## 2. 新的研究问题

核心问题从“完整 VIL 预测能否比确定性基线更准”调整为：

> 在雷达观测部分缺失、时间观测不完整、但仍有卫星互补观测的条件下，
> Local/Global latent world model 是否比确定性或仅 decoder 不确定性的模型
> 更能推断隐藏天气状态、预测未来，并给出可靠的不确定性？

需要验证的能力：

1. 在雷达缺测时利用 IR 和全局上下文推断缺失区域的天气状态；
2. 保持多步潜在演化的时序一致性，而不是只做最后一帧的局部外推；
3. 将 latent 不确定性转化为可校准的概率预报和下游事件判别；
4. 通过干预/消融确认收益来自 global/local latent，而不是 decoder 噪声。

## 3. 推荐的任务与目标

### 主任务（推荐先做）

**部分观测下的多模态 VIL 临近预报**

- 输入：历史 VIL + IR069/IR107；
- 对 VIL 施加可控的 radar spatial masking 和 temporal observation dropout；
- IR 保留作互补观测；
- 输入显式带 validity mask，区分真实零值和缺失观测；
- 输出：未来 VIL（主目标）；
- 可选辅助目标：未来 IR069/IR107，用于迫使共享 latent 表示跨模态天气状态。

### 下游目标

- 强回波/强降水事件检测（阈值 CSI/POD/FAR、提前量）；
- 真实降水标签可用时，评估降水量/降水强度；
- 当前 SEVIR 只有 VIL，没有真实雨量标签：VIL 只能做代理，不能直接声称预测
  真实降水。若要以降水作为最终卖点，需要额外接入雨量站/雷达定量降水数据。

### 为什么不直接把目标换成降水或未来 IR

- 仅换标签不一定迫使模型学习 world state；局部外推仍可能解决。
- 降水需要额外标签数据。
- 因此建议：**VIL 保留作主输出，先改变观测条件/训练任务，再逐步加入未来 IR
  辅助目标和降水下游评估**。

## 4. 对比基线

### 内部

- A：确定性多模态 latent world model；
- A2：确定性 latent + Gaussian decoder（无 latent sampling、无 latent KL）；
- B：Local Gaussian RSSM；
- C：Hierarchical Gaussian RSSM（K=8 暂时固定）；
- C-no-loading：关闭 global loading；
- 消融：VIL-only、no-reconstruction 等。

### 外部（必须在同一缺失任务、同一 split、同一评价条件下比较）

- Persistence（最低下界）；
- ConvLSTM / SimVP（便宜、经典）；
- Earthformer（SEVIR 上最有代表性的公开强时空 baseline）；
- DGMR / NowcastNet（Nature 级概率/生成式临近预报，强但重，作为后续强参考）；
- 不建议直接使用 GraphCast / Pangu / FourCastNet 等全球天气模型作同任务比较。

外部 baseline 需要额外环境/算力，且必须在相同 masking 与评价协议下重新训练或
适配。外部模型只作为对比，不改变本项目“不新增大 backbone”的主模型路线。

## 5. 指标

- 点预测：全区域及 masked-region MSE/MAE/CSI/POD/SUCR/BIAS；
- 概率：mixture NLL、CRPS、coverage、predictive interval width；
- 修复后的 Energy Score（p=1）和 Variogram Score；
- 不确定性：latent-induced variance、decoder conditional variance、总方差；
- 误差—不确定性关系；
- Global Mist intervention：固定 global factor 为条件均值后比较预测分布；
- global rank / global covariance contribution / cross-region covariance；
- 下游强降水事件和（若有真实标签的）降水量指标。

## 6. 实验顺序

1. **已完成**：修复 p=1 Energy Score、MC validation、RNG 隔离、
   latent/decoder variance decomposition；对现有 B/C/C-no-loading checkpoint
   做 32/128-window MC=20 公平评估。
2. 实现 A2，并检查新 MC validation 下的训练稳定性和 early stopping；
3. 加入 mask-aware 训练/评估：radar spatial mask、temporal dropout、IR 互补；
4. 补外部 baseline：Persistence、ConvLSTM/SimVP，资源允许时 Earthformer；
5. 做 Global Mist intervention、loading/global covariance 诊断和缺失观测消融；
6. 在结果明确后，再决定是否扩大为完整数据正式训练和多 seed 比较。

## 7. 决策边界

- Global factor 暂固定 K=8；不做 K=4/16 消融，直到 Global Mist 是否被使用
  这件事先被回答；
- 当前不加入 Diffusion、复杂 Transformer 或新的大型 backbone；
- 正式比较必须同数据、同预算、同 seed 协议，多 seed/event bootstrap 在后续
  正式实验进行；
- 不以 global KL 单独判定 collapse；以 intervention、loading、方差分解和
  下游指标联合判断。

## 8. 成功/失败判据

**支持原 idea 的最低证据**：

- 在部分观测条件下，C（或 B）相对 A/A2 在 masked-region 点预测或概率指标上
  有可重复优势；
- latent-induced variance 和/或 global factor 的干预效应与误差/不确定性有
  可解释关系；
- 同任务下具备与外部强 baseline 的公平比较。

**如果没有出现这些证据**：

- 不能继续把“Hierarchical Global Mist 有效”作为主结论；
- 可以诚实收缩为“不确定性感知的确定性 nowcasting 模型”，或重新设计任务/
  全局机制；不强行证明 Global Mist。

## 9. 给上游审查的问题

1. 主任务是否应正式转为“partial-observation multimodal nowcasting”，并把
   future IR 作为辅助目标？
2. 是否必须引入真实降水标签/雨量数据？当前只有 VIL，降水故事需要明确代理限制。
3. 外部强 baseline 的投入：Earthformer 是否作为必跑对象？DGMR/NowcastNet 是否
   作为参考模型？
4. 当前 staged 数据上先做完整 mask/消融 pilot，还是直接进入更大的 train subset？
5. 对 Gaussian 模型，正式训练前是否允许先试 3e-5/1e-4 学习率和更稳的
   validation/early-stop 协议？
