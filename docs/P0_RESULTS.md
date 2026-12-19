# P0 补充诊断结果（2026-12-18）

本文件记录 P0.1–P0.3 的首轮结果。主结果使用 **128-window** 官方 staged
validation 子集、MC=20、seed=0、batch=2、AMP，p=1 Energy Score；同一子集的
32-window 结果也已生成，方向一致但样本更少。完整 JSON、CSV 和曲线在
`outputs/p0-diagnostics/`（该目录不进入 git）；主要图已复制到
`docs/figures/`。

## 1. P0.1 Multi-scale variance decomposition

### 1.1 全区域 latent fraction 随尺度变化

`Latent fraction = latent_variance_R / total_variance_R`，按 valid 区域平均：

| region size r | Stage B | Stage C | C-no-loading |
| ---: | ---: | ---: | ---: |
| 1 | 0.0039 | 0.0065 | 0.0054 |
| 4 | 0.0470 | 0.0771 | 0.0627 |
| 8 | 0.1201 | 0.1923 | 0.1525 |
| 16 | 0.2300 | 0.3540 | 0.2702 |
| 32 | 0.3435 | 0.5142 | 0.3832 |
| 64 | 0.4338 | 0.6510 | 0.4771 |

![P0 multi-scale variance](figures/p0_regional_variance_full_128.png)

- 隐状态方差随空间平均而下降，但 decoder 的独立像素噪声下降更快（约 1/N），
  所以 latent fraction 随尺度显著上升。
- 在所有尺度上，Stage C 的 latent fraction 高于 Stage B 和 C-no-loading；
  C 的 latent variance 也更大，decoder variance 与其他模型接近。
- 这说明 global/local latent 的差异主要体现在**大尺度、空间相关的不确定性**，
  而不是单像素 uncertainty。

### 1.2 全区域点预测与概率指标

| model | scale | MSE | CRPS | coverage 0.9 | width 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage B | 1 | 0.01064 | 0.04278 | 0.8723 | 0.1858 |
| Stage B | 64 | 0.003576 | 0.03316 | 0.0609 | 0.00512 |
| Stage C | 1 | 0.007865 | 0.03587 | 0.9067 | 0.1768 |
| Stage C | 64 | 0.001782 | 0.01935 | 0.1821 | 0.00720 |
| C-no-loading | 1 | 0.008179 | 0.03638 | 0.8998 | 0.1725 |
| C-no-loading | 64 | 0.001975 | 0.02081 | 0.1429 | 0.00542 |

### 1.3 r=64 区域类别

| model | category | latent fraction | MSE | CRPS | coverage 0.9 |
| --- | --- | ---: | ---: | ---: | ---: |
| Stage B | full | 0.4338 | 0.003576 | 0.03316 | 0.0609 |
| Stage C | full | 0.6510 | 0.001782 | 0.01935 | 0.1821 |
| C-no-loading | full | 0.4771 | 0.001975 | 0.02081 | 0.1429 |
| Stage B | valid_echo | 0.4225 | 0.005350 | 0.04668 | 0.0626 |
| Stage C | valid_echo | 0.6053 | 0.002750 | 0.02751 | 0.1692 |
| C-no-loading | valid_echo | 0.4721 | 0.003012 | 0.02997 | 0.1187 |
| Stage B | strong_echo | 0.1949 | 0.1585 | 0.3684 | 0.0013 |
| Stage C | strong_echo | 0.3616 | 0.1065 | 0.2715 | 0.0142 |
| C-no-loading | strong_echo | 0.2693 | 0.1049 | 0.2647 | 0.0204 |

- 在 strong_echo 区域，C 的 latent fraction 最高；但 C-no-loading 的 strong_echo
  MSE 略低于 C，说明强回波区域的收益还不能简单归因于 global loading。
- 所有模型的 90% 区域覆盖在 r=64 都远低于 nominal，且 r=1 时接近 0.9：
  当前模型的不确定性在细尺度校准较好，但**区域平均尺度明显过度自信**。
  这给后续 P2/P3 的 latent/mask 更新实验提供了明确目标。

## 2. P0.2 Global factor intervention

### 2.1 Stage C 干预结果（128 windows，overall）

| mode | MSE | mixture NLL | CRPS | Energy | latent var r=1 | latent fraction r=64 | coverage 0.9 r=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 507.40 | -2.3741 | 0.035925 | 23.291 | 3.56e-5 | 0.651 | 0.182 |
| global_mean_only | 507.48 | -2.3673 | 0.035928 | 23.292 | 2.78e-5 | 0.508 | 0.153 |
| local_mean_only | 508.96 | -2.3545 | 0.035992 | 23.326 | 8.55e-6 | 0.530 | 0.152 |
| all_mean | 509.06 | -2.3392 | 0.035996 | 23.328 | 0 | 0 | 0.108 |
| global_mean_history | 507.45 | -2.3710 | 0.035929 | 23.292 | 3.19e-5 | 0.625 | 0.173 |
| global_mean_future | 507.43 | -2.3707 | 0.035925 | 23.291 | 3.15e-5 | 0.556 | 0.161 |
| global_mean_both | 507.48 | -2.3673 | 0.035928 | 23.292 | 2.78e-5 | 0.508 | 0.153 |

![Stage C interventions](figures/p0_c_intervention_variance_full_128.png)

- 固定 global sampling 后，r=64 latent fraction 从 0.651 降到 0.508，
  overall NLL 从 -2.3741 变差到 -2.3673；固定 local sampling 后 NLL 变差更大
  （-2.3545）；全部固定时 -2.3392。两种 latent 都对整体概率评分有贡献，
  global 的贡献较小但非零。
- global 历史/未来分别干预的差异很小；看不出 posterior/future 哪一阶段单独主导。
- 但 global intervention 对 MSE/CRPS/Energy 的影响非常小；当前 global factor
  更像是影响**大尺度不确定性**，而不是提升中心预测或整体概率评分。

### 2.2 其他模型

- C-no-loading：normal 与 global_mean_only 完全一致（loading 为零，global
  不影响预测）；local_mean/all_mean 使 NLL 从 -2.3464 降到 -2.3185、MSE 变差。
- Stage B：local_mean_only 将 MSE 686.17→684.91，但 NLL 从 -2.2054 恶化到
  -2.1882，CRPS 基本不变；local latent 的作用是混合的。

这还不是 P5 的最终判定；需要 P3 的 cross-region observation update 和
masked-region 实验来判断 global/local latent 是否真的能更新信息。

## 3. P0.3 区域概率指标

有效像素对归一化后的 dense near/medium/far Variogram（128 windows，normal）：

| model | legacy variogram | near | medium | far | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage B | 20.914 | 0.04107 | 0.02890 | 0.03023 | 0.03384 |
| Stage C | 19.148 | 0.03842 | 0.02607 | 0.02623 | 0.03075 |
| C-no-loading | 18.857 | 0.03739 | 0.02586 | 0.02631 | 0.03031 |

- 新 normalized 指标已用有效像素对权重归一化，并排除没有有效对的帧；
  `variogram` legacy 字段保持不变，旧结果可复核。
- C 的 normalized variogram 优于 B，C-no-loading 略优于 C；这一方向与 legacy
  结果一致。各干预模式之间的 normalized variogram 差异很小。

## 4. 结论

1. **P0.1 找到清晰的结构**：Stage C 的 latent variance 最大，且 latent
   fraction 随空间尺度上升；在 r=64 达到 0.65（B 为 0.43，no-loading 为 0.48）。
2. **不确定性仍主要来自 decoder，尤其是在细尺度**；latent 只在较大尺度相对
   重要。
3. **P0.2 没有证明 global factor 对中心预测有强贡献**：固定 global sampling
   只轻微影响整体 NLL/CRPS，但明显降低大尺度 latent fraction；local sampling
   对 NLL 的影响更大。
4. **区域概率校准仍需修复**：r=1 的 90% coverage 约 0.9，但 r=64 只有
   0.06–0.18，模型对区域平均过于自信。这比单像素 coverage 更严格地暴露了
   模型的 `latent/decoder` 结构与大尺度空间相关性之间的差距。
5. P0.3 的归一化 Variogram 已可用于后续 masked-region 评价；当前方向与 legacy
   一致。

P0.4 的 analytic regional mixture、spread-skill、PIT、shuffle control 和
event-level bootstrap 结果见 [P0_4_RESULTS.md](P0_4_RESULTS.md)。

## 5. 可复核产物

- 区域汇总：
  - `outputs/p0-diagnostics/normal128/regional_summary.csv`
  - `outputs/p0-diagnostics/interventions128/overall_summary.csv`
  - `outputs/p0-diagnostics/interventions128/regional_summary.csv`
- 图：
  - `docs/figures/p0_regional_variance_full_128.png`
  - `docs/figures/p0_regional_metrics_full_128.png`
  - `docs/figures/p0_c_intervention_variance_full_128.png`
- 代码/命令：
  - `scripts/evaluate_probabilistic.py --regional-metrics`
  - `scripts/summarize_regional.py`
  - `scripts/summarize_evaluations.py`
- 当前测试：**85 个 pytest 通过**。

以上结果均基于现有 B/C/C-no-loading checkpoint，未重新训练；且尚未做
paired event-level bootstrap。P1 A2 和 P2/P3 的 masked/cross-region 实验仍是
下一阶段决定 Global Mist 价值的关键。
