# 研究主线：不确定性表示与观测更新

更新日期：2026-12-19。本文记录几轮实验后形成的核心研究问题和逻辑链，供上游
审查与后续实验决策使用。

## 1. 已经经历的发现

| 阶段 | 发现 |
| --- | --- |
| 最初 | 多模态信息如何融合到同一个世界状态？ |
| 第一轮 | 完整雷达观测下，IR/卫星信息对 VIL 点预测增益很小。 |
| 第二轮 | 逐像素预测中，latent 只贡献不到 1% 的方差；总不确定性主要来自 decoder。 |
| 第三轮 | 空间尺度放大后，latent 的方差贡献达到约 65%（Stage C, r=64）。 |
| 当前 | 模型严重低估大尺度区域平均中的相关不确定性；r=64 的 90% 区域 coverage 只有约 0.06–0.18，而 r=1 接近 nominal。 |

这些结果把问题从“有没有 latent”推进到“latent 是否表达了正确的空间相关结构”。

P0.4 之后，这个判断更明确：analytic Gaussian-mixture 也确认 r=64 的 90% 区域
coverage 只有约 0.07–0.21，且 PIT 明显偏离 uniform；同时 event-level bootstrap
显示 C 相对 C-no-loading 的区域 CRPS/MSE/coverage/spread-skill 改善显著
（NLL 在 event-level 不显著），global/local sampling intervention 都会降低
区域概率性能，但整体 MSE 的 global 效果不显著。因此 Representation 问题仍然
是当前主线，且需要 multi-scale probabilistic supervision 来改善。

## 2. 两个相互联系、可独立验证的问题

### 问题一：Representation

如何让世界模型正确表达具有空间相关性的多尺度不确定性？

- 对应 P0.1/P0.4 的多尺度方差、区域 Gaussian mixture、spread-skill、coverage、
  PIT 和空间相关性诊断；
- 对应 P1.5 的 multi-scale probabilistic supervision；
- 核心判据不是“某种 latent 的方差更大”，而是**区域预测分布是否更准确、
  更校准、且不无差别放大方差**。

### 问题二：Update

如何利用新增的局部、多模态观测，更新整个世界状态中的相关不确定性？

- 对应 P2 的 partial-observation protocol；
- 对应 P3 的 cross-region observation update / “两个粒子”实验；
- 目标不是只更新被观测区域，而是检验观测能否通过 latent 影响其他区域，
  并且这种更新是否被 Global Mist intervention 削弱。

## 3. 研究逻辑链

如果两个问题能够统一解决，研究逻辑可以表述为：

\[
\boxed{
\text{Representation（不确定性表示与多尺度指导）}
\rightarrow
\text{Calibration（区域概率校准）}
\rightarrow
\text{Observation Update（局部观测更新）}
}
\]

重点看好 **multi-scale probabilistic supervision** 与 **cross-region observation
update** 之间的联系：模型只有先学到较正确的相关不确定性，才可能通过一次局部
观测合理地修正其他区域的状态。

当前新增的 U-statistic Gaussian-mixture CRPS、P1.6 shared-noise control 和
Cross-region update 实验，分别用于检验：表示是否被训练出来、简单空间相关是否
足以解释、以及学习型 latent 是否能在局部观测后更新其他区域。

## 4. 当前不做的方向

- 不修改 backbone；
- 不增加 Global Factor 维度 K（暂固定 K=8）；
- 不实现显式低秩协方差 Bayesian Update；
- 不引入 Diffusion、Transformer 或新的大型 backbone。

## 5. P0–P5 与两个问题的对应

| 计划 | 对应问题 | 关键输出 |
| --- | --- | --- |
| P0.1/P0.4 | Representation | 多尺度方差分解、analytic mixture、spread-skill、PIT、空间相关性控制 |
| P1 | 基础模型 | A2、尺度放大训练、稳定性 |
| P1.5 | Representation | multi-scale probabilistic supervision |
| P2 | Update | partial observation protocol、masked reconstruction |
| P3 | Update | cross-region observation update |
| P4 | 公平比较 | 外部 baseline、统计协议 |
| P5 | 研究决策 | latent stochasticity、Global Mist、Bayesian Update 的判定 |

## 6. 成功标准

- 区域多尺度概率指标（CRPS、coverage、normalized Variogram）在相同协议下
  稳定改善；
- 改进不是简单通过放大 decoder variance 获得；
- 在局部观测恢复时，模型能合理降低其他相关区域的不确定性，且误差改善与
  不确定性变化匹配；
- global intervention 能削弱对应的跨区域更新优势，从而支持 Global Mist 的
  因果贡献；
- 若做不到，也应在文档中明确报告负结果，而不是强行证明 Global Mist。
