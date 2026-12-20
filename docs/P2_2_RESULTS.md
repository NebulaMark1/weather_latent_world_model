# P2.2 — Multi-scale spatial uncertainty

日期：2026-12-20  
状态：P2.2 完成；calibration、selection、controls 和 independent evaluation
均已完成。原始 P1/P2.0/P2.1 记录保留。

## 1. 固定条件

- checkpoint：C-no-loading regional，best epoch 16；
- 冻结全部模型参数；
- 不训练 backbone；
- 不修改 `lambda_region`；
- 保留 MC=20 和原始 latent sampling；
- 所有 noise configuration 在同一 window 上共享 latent rollout；
- calibration 使用 71 个 target-valid events；
- independent 使用 142 个 target-valid events；
- test split 未使用；
- 原始 P1、P2.0、P2.1 记录保留。

## 2. 多尺度空间噪声

对最终相关核尺度 ℓ，使用 P2.1 的 zero-padded separable Gaussian field
`G_ℓ`。多尺度 decoder noise 为

```text
eta = sqrt(alpha_0) epsilon
    + sum_k sqrt(alpha_k) G_{l_k}
    + sqrt(alpha_g) g
sum alpha = 1, alpha >= 0
```

所有 basis noise 相互独立；每个 mixture component 单独计算。解析投影方差
由缓存 basis 方差线性组合：

```text
V_w = alpha_0 ||v||^2
    + sum_k alpha_k ||B_{l_k}^T v||^2
    + alpha_g (1^T v)^2
v = w * sigma
```

实现：

[multiscale_noise.py](../sevir_hwlm/evaluation/multiscale_noise.py)

- `SpatialNoiseConfig` 表示 independent / finite-length / global basis 权重；
- 所有候选共用一次 window forward；
- P2.2 evaluation 中噪声 RNG 使用 private generator，model latent sampling
  不再被 ensemble sample 的 epsilon 消耗；
- `evaluate_event_metrics.py` 和 `evaluate_signed_projections.py` 支持
  `--noise-config-json`；后者还支持逐尺度 global rho 诊断。

## 3. 审计与 P2.1/P2.0 修正

### 3.1 P2.1 候选数

`p21_calibration_candidates.csv` 实际为 **51** 个候选：
1 independent + 20 global + 30 finite。P2.1 文档原写的 52 已修正为 51。

### 3.2 P2.1 r64 finite-global 报告

原 P2.1 文档的手工 bootstrap CI 与 pairwise CSV 不一致。统一采用
`p21_target_pairwise_bootstrap.csv` 的 seed=0、142 events：

```text
finite - global rho=0.3 r64:
  mean = -0.0002649
  95% CI = [-0.0004810, +0.0000030]   # 跨 0
```

审计原始数据：
[p22_audit_p21.json](data/p22_audit_p21.json)。

### 3.3 P2.0 与 P2.1 calibration global rho=0.25

两者的 event set、window set、checkpoint、MC=20、seed=0 一致：71 events，
每个 event 1 window。主要差异是聚合协议：

- P2.0：按所有有效 region-lead 计数加权；
- P2.1：先在每个 event 内平均，再令 events 等权。

在 global rho=0.25 上：

| scale | P2.1 event-equal | P2.0-style region-weighted | P2.0 published |
| ---: | ---: | ---: | ---: |
| 8 | 0.027296 | 0.027123 | 0.027127 |
| 32 | 0.020131 | 0.019890 | 0.019911 |
| 64 | 0.016551 | 0.016246 | 0.016300 |

聚合协议解释了大部分差异；剩余约 4e-6–5.3e-5 处于独立 MC run/数值汇总
差异范围。P2.2 统一使用 event-equal 聚合。审计表：
[p22_audit_p20_p21_global025.csv](data/p22_audit_p20_p21_global025.csv)。

### 3.4 Signed mean projection 与 event regional mean

P2.1 两套 evaluator 的 mean projection 与 event regional mean CRPS 相差最大
约 6.6e-6。原因是 event evaluator 为 ensemble metrics 从全局 RNG 抽取
epsilon，而 signed evaluator 不抽取；这改变了后续 latent MC draw 的 RNG
序列。P2.2 的 config 路径为所有 decoder noise 使用 private generator；
CPU smoke 验证同 config 下 signed mean projection 与 event regional mean
CRPS 完全一致。

## 4. Calibration 与 selection

### 4.1 候选与搜索

- 粗网格：
  - M0：P2.0 global rho=0.25，1 个候选；
  - M1：66 个单尺度候选（length ∈ {4,8,12,16,20,24,32,48,64,96,128}，
    rho ∈ {0.25,0.375,0.5,0.625,0.75,1.0}）；
  - M2：66；M3：66；M4：286；M5：1001（0.1 simplex）；
  - 共 1486 个 coarse 候选。
- 局部 refinement：围绕各多尺度模型 coarse 最优，使用 0.025 step、
  ±0.05 neighborhood；M2/M3/M4/M5 分别 11/19/51/233 个 local 候选。
- 合并后去重 1798 个候选。
- 所有候选共用每个 window 的一次 latent forward；解析方差由 basis
  variance 线性组合。

### 4.2 主标准 S_regional

`S_regional` 候选（event-equal，calibration 71 events）：

| model family | family winner | S |
| --- | --- | ---: |
| M0 global | global rho=0.25 | 0.021326 |
| M1 spatial | length=20, rho=0.5 | 0.021122 |
| M2 ind+16+global | ind=.425, l16=.55, g=.025 | 0.021116 |
| M3 ind+16+64 | ind=.475, l16=.45, l64=.075 | 0.021116 |
| M4 ind+16+64+global | ind=.475, l16=.45, l64=.075, g=0 | 0.021116 |
| M5 ind+4+16+64+global | ind=.275, l4=.35, l16=.275, l64=0, g=.10 | 0.021105 |

M4 family winner与 M3 最优 weights 相同（g=0）；M5 的 raw coarse/local
最优为 `ind=.275,l4=.35,l16=.275,l64=0,g=.10`。这些差异都在约 1e-5 量级，
远小于 P2.1 的 finite-vs-global 效应量。

预先定义的 simplicity preference（tolerance 1e-4）：由于 M1 与 raw best
的 S 差值仅约 1.7e-5，主标准最终保留 **M1_spatial length=20,rho=0.5**
（2 个 basis），而不是 M5。raw best 明确保留在报告中。M1 的最优 length
在 calibration bootstrap 下不稳定：length=16 与 length=20 的权重
nonzero frequency 分别为 0.623 与 0.343。

### 4.3 辅助标准 S_joint

signed 辅助搜索只在这个 19 个候选的 calibration regional shortlist 上运行
（不是全 1798 候选），并使用 S_regional 和三个 signed directions 的
r8/r32/r64。M1 是上述细调单尺度 M1 reference；其
`S_regional=0.0211223`、`S_signed=0.0136897`。

辅助标准选出：

```text
M5  ind=.300, l4=.300, l16=.300, l64=.050, g=.050
S_regional=0.0211053
S_signed=0.0136176
S_joint=0.9969644
```

相对 M1 reference：regional ratio 0.99920，signed ratio 0.99473。
辅助标准与主标准明确分开；没有用 independent 决定采用哪一个标准。

### 4.4 Selection stability

5000 次 calibration event bootstrap：

- raw regional 最优家族在 bootstrap 中 **100%** 为 M5；
- M5 family 的 bootstrap 选择权重 median/IQR（length/global）：
  - l4 0.325 [0.325,0.350]，nonzero 1.000；
  - l16 0.275 [0.250,0.300]，nonzero 1.000；
  - l64 0.025 [0.000,0.050]，nonzero 0.589；
  - global 0.075 [0.050,0.100]，nonzero 0.915；
- single-family best - multiscale best 的 bootstrap 分布：mean 1.62e-5，
  IQR [1.37e-5, 1.86e-5]；multiscale 在 bootstrap 中 100% lower。
- M1 的 length 不稳定（l16 vs l20），M5 的长距离/global 权重非零频率较高，
  但数值幅度小。

这些结果说明：多尺度在 calibration 上有极小的稳定 S_regional 优势，
但绝不支持“参数更多必然值得”；因此仍需 independent 验证。

数据：
[p22_regional_candidates.csv](data/p22_regional_candidates.csv)、
[p22_regional_family_winners.csv](data/p22_regional_family_winners.csv)、
[p22_regional_selection.json](data/p22_regional_selection.json)、
[p22_selector_weight_stability.csv](data/p22_selector_weight_stability.csv)、
[p22_signed_shortlist.json](data/p22_signed_shortlist.json)、
[p22_signed_shortlist_metrics.csv](data/p22_signed_shortlist_metrics.csv)、
[p22_joint_selection.json](data/p22_joint_selection.json)。

## 5. Independent evaluation

### 5.1 Event metrics

142 target-valid independent events。M0/P21 为历史 P2.0/P2.1 结果；M1/M2/M3/
P22_joint_best 为 P2.2 新结果（config path、private noise RNG）。M4 与 M3
权重相同（global=0），不作为独立模型重复评估；raw M5 未作为最终入选配置，
这里评估的是 joint-selected M5。

| model | S_regional | cov90 r64 | cov90 r128 | root spread-skill r64 | r128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 global rho=.25 | 0.021209 | 0.935 | 0.960 | 0.857 | 1.038 |
| P21 spatial l16 rho=.5 | 0.020966 | 0.887 | 0.849 | 0.636 | 0.458 |
| M1 spatial l20 rho=.5 (selected regional) | 0.020977 | 0.913 | 0.887 | 0.739 | 0.550 |
| M2 ind+l16+global | 0.020965 | 0.909 | 0.897 | 0.719 | 0.581 |
| M3 ind+l16+l64 | 0.020970 | 0.914 | 0.909 | 0.745 | 0.627 |
| P22 joint (M5 l4/l16/l64/global) | **0.020951** | 0.912 | **0.924** | 0.736 | **0.698** |

Paired event bootstrap（142 events）：

- P22 joint - M1 selected regional：**-2.63e-5**，
  95% CI [-3.12e-5, -2.10e-5]；
- P22 joint - P2.1 spatial l16：**-1.51e-5**，
  95% CI [-6.51e-5, +2.51e-5]（跨 0）；
- M1 l20 - P2.1 l16：**+1.12e-5**（M1 l20 略差），
  95% CI [-4.21e-5, +5.41e-5]（跨 0）；
- M2 - M1 l20：-1.17e-5，95% CI [-1.92e-5, -5.75e-6]；
- M3 - M1 l20：-7.49e-6，95% CI [-1.02e-5, -5.37e-6]。

因此多尺度对 P2.2 的 fine-tuned M1 有统计可见但幅度极小的收益；对 P2.1
原始 l16 单尺度并不显著。coverage/spread-skill 的改善主要体现在 r128：
P21 l16 r128 coverage90 0.849/spread balance 0.458；P22 joint 为 0.924/
0.698，但仍低于 1。

完整 target model summary / pairwise / event-only 表：
[p22_target_model_summary.csv](data/p22_target_model_summary.csv)、
[p22_target_pairwise_bootstrap.csv](data/p22_target_pairwise_bootstrap.csv)、
[p22_event_only_summary.csv](data/p22_event_only_summary.csv)、
[p22_event_only_pairwise.csv](data/p22_event_only_pairwise.csv)。

### 5.2 Signed metrics

目标 signed 文件包含 3 个 signed directions × 5 scales（mean projection 由
event metrics/诊断另行处理）。signed composite（3 个方向、5 scales）：

| model | signed composite CRPS | signed MAE | G |
| --- | ---: | ---: | ---: |
| M0 global rho=.25 | 0.016387 | 0.019454 | 0.003067 |
| P21 spatial l16 rho=.5 | 0.014907 | 0.019454 | 0.004547 |
| M1 spatial l20 rho=.5 | 0.015004 | 0.019454 | 0.004450 |
| P22 joint (M5) | **0.014816** | 0.019454 | **0.004637** |

P22 joint - M1：signed composite **-1.871e-4**，95% CI
[-2.422e-4, -1.234e-4]；P22 joint - P2.1 spatial l16：**-9.01e-5**，
95% CI [-1.296e-4, -4.49e-5]。因此多尺度对 signed composite 的收益
比 regional S 更清晰，但仍只有约 0.6%–1.2% 的相对幅度。

15 个 signed item 的 paired event bootstrap（P22 vs M1）：
Holm 校正后 10/15 项 p<0.05；方向不一致。例如 center r8 P22 更差
(+7.11e-5，Holm p<0.05)，center r16/r32 P22 更好；left/top 的 r8/r16
多数 P22 更好。P22 vs P2.1 l16：Holm 校正后 7/15 项 p<0.05，且 r64/128
的多数项不显著。完整 15×2 表：
[p22_signed_items_P22_vs_M1.csv](data/p22_signed_items_P22_vs_M1.csv)
和
[p22_signed_items_P22_vs_P21.csv](data/p22_signed_items_P22_vs_P21.csv)。

各 signed direction 的 pooled spread-skill ratio（跨 scales 汇总）：

| model | left-right | top-bottom | center-surround |
| --- | ---: | ---: | ---: |
| P21 l16 | 0.719 | 0.768 | 0.737 |
| M1 l20 | 0.710 | 0.758 | 0.712 |
| P22 joint | **0.782** | **0.836** | **0.819** |

P22 仍低于 1，但比 M1/P21 更接近 1；signed coverage 也显示显著方向/尺度
变化（例如 center r32 coverage90 从 M1 的 0.741 提高到 P22 的 0.886）。
完整 signed 表：
[p22_signed_full_metrics.csv](data/p22_signed_full_metrics.csv)。

## 6. Controls

### 6.1 Variance-matched Global（逐尺度诊断基线）

> **P2.3A correction（2026-12-20）**：P2.2 的
> `calibrate_p22_variance_match.py` 对 `v0`、`v1_global`、`v1_spatial`、
> `latent_var` 使用了未加 valid mask 的 `.mean()`，只有 spatial total
> variance 用了 mask。P2.3A 统一为先沿 MC 维平均、再对同一 valid mask 做
> masked mean，并加入分量求和、rho 范围与匹配方差断言。旧结果原样保留在
> 本文件及 `outputs/p23a-diagnostics/legacy_p22_variance/`；修正后的
> rho 为 8/16/32/64/128 = 0.4805/0.4297/0.2993/0.1387/0.0571，
> 修正后的 independent comparison 与 bootstrap 见
> [P2_3A_RESULTS.md](P2_3A_RESULTS.md)。下面的
> P2.2 数值仅作为历史记录，不再作为机制结论依据。

对 P2.1 Spatial l16 rho=.5，在 calibration 上按 scale 匹配 regional mean
平均 predictive variance，得到 matched global rho：

| scale | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| matched global rho | 0.5113 | 0.4564 | 0.3175 | 0.1469 | 0.0599 |

独立评估（P21 spatial l16 - variance-matched global，142 events；负值表示
spatial 更好）：

| scale | regional CRPS diff | signed CRPS diff | signed coverage90 diff | signed pvar spatial / global |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +2.33e-5 | -2.42e-4 | +0.041 | 0.000386 / 0.000257 |
| 16 | +1.50e-6 | -1.24e-3 | +0.149 | 0.000574 / 0.000146 |
| 32 | +1.13e-6 | -2.27e-3 | +0.298 | 0.001244 / 0.000148 |
| 64 | +3.76e-5 | -2.48e-3 | +0.404 | 0.001475 / 0.000116 |
| 128 | +9.86e-5 | -2.14e-3 | +0.437 | 0.000785 / 0.000067 |

当 regional-mean 方差被 calibration 匹配后，global 的 regional CRPS 在
r8/r64/r128 反而略低（差异约 2e-5–1e-4）；但 spatial 的 signed CRPS 在
所有 scale 明显更低、signed coverage 明显更高，signed predictive variance
也大得多。该 baseline 不是统一生成模型，只是逐尺度诊断；它说明有限相关
结构的主要优势在 **空间差值（signed projection）**，而不是在区域均值的
边际 CRPS。完整表：
[p22_variance_match_comparison.csv](data/p22_variance_match_comparison.csv)
和
[p22_variance_match_comparison.json](data/p22_variance_match_comparison.json)。

## 7. Diagnostics

### 7.1 Lead groups

P22 joint - M1 selected regional 的 regional CRPS 差值（负值 P22 更好；
event bootstrap 5000 次；每个 lead group 只用该组有有效 target 的事件）：

- r8：lead 1-4 +5.20e-5（P22 差），lead 5-8 -4.11e-5，lead 9-12 -9.54e-5；
- r16：lead 1-4 -3.00e-5，lead 5-8 ~0，lead 9-12 +2.42e-5（P22 差）；
- r32：lead 1-4 -1.45e-4，lead 5-8 -4.74e-5，lead 9-12 +5.06e-5；
- r64：lead 1-4 -1.28e-5，lead 5-8 -1.09e-5，lead 9-12 -2.73e-6；
- r128：lead 1-4 +2.54e-4（P22 差），lead 5-8 +1.25e-4，lead 9-12 -1.38e-4。

lead group 的有效事件数为 138/139（142 target-valid events 中有 4/3 个
events 的某个 lead group 无有效 target；bootstrap 不把无效 lead group 当 0）。
收益明显随 scale/lead 变化，P22 在早 lead 的改善与晚 lead 的劣化并不统一。

### 7.2 Intensity groups

high/low intensity 事件数 79/63。P22 - M1：

| scale | high | low | high-low difference |
| ---: | ---: | ---: | ---: |
| 8 | -4.71e-5 | -1.88e-5 | -2.83e-5 (CI 跨 0) |
| 16 | -2.03e-6 | +5.12e-6 | -7.15e-6 (CI 跨 0) |
| 32 | -6.74e-5 | +5.10e-6 | -7.25e-5 (CI 跨 0) |
| 64 | -7.59e-6 | -1.08e-5 | +3.17e-6 (CI 跨 0) |
| 128 | +1.90e-4 | -1.51e-4 | +3.40e-4 (CI [8.56e-5, 6.41e-4]) |

r128 的 high-intensity 组 P22 更差、low-intensity 组更好，差异显著；其他
scale 的 high-low 差异 CI 跨 0。强度交互是存在的，但不是方向一致的单调收益。

coverage90（regional mean）：

| model | r64 high/low | r128 high/low |
| --- | ---: | ---: |
| M1 | 0.912 / 0.914 | 0.886 / 0.889 |
| P22 joint | 0.911 / 0.914 | 0.929 / 0.919 |

### 7.3 Variance decomposition

每个 scale/lead/region 的 latent mean variance 与 decoder independent /
correlated variance（sum=total）。r128：

| model | projection | latent | decoder independent | decoder correlated | total |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 | mean | 7.0e-6 | 2.0e-7 | 3.56e-4 | 3.63e-4 |
| P22 | mean | 7.0e-6 | 1.0e-7 | 5.78e-4 | 5.85e-4 |
| M1 | center_minus_surround | 1.6e-5 | 1.8e-6 | 9.12e-4 | 9.29e-4 |
| P22 | center_minus_surround | 1.6e-5 | 1.1e-6 | 5.74e-4 | 5.91e-4 |
| M1 | left_minus_right | 2.0e-5 | 1.0e-6 | 1.04e-3 | 1.06e-3 |
| P22 | left_minus_right | 2.0e-5 | 6.0e-7 | 7.23e-4 | 7.43e-4 |
| M1 | top_minus_bottom | 1.7e-5 | 8.0e-7 | 1.03e-3 | 1.05e-3 |
| P22 | top_minus_bottom | 1.7e-5 | 5.0e-7 | 7.01e-4 | 7.18e-4 |

P22 在 r128 增加 regional-mean 总方差（coverage 从 0.887 提高到 0.924），
同时降低 signed projection 的 decoder correlated variance。也就是说，
“把更多方差放在区域均值”与“提高 signed 方向 CRPS”不是同一目标；两者存在
可观察的 trade-off。完整分解：
[p22_diagnostics_variance.csv](data/p22_diagnostics_variance.csv)。

### 7.4 r64/r128 tail 与 high-error events

以 baseline P21 l16 的 r128 event CRPS 上四分位定义 high-error events：
36/142 events，阈值 0.010797。P22/P21 的 tail：

| model | q95 CRPS r64 | q95 CRPS r128 | high-error cov90 r64 | high-error cov90 r128 | high-error cov95 r128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 global | 0.04139 | 0.03036 | 0.836 | 0.868 | 0.897 |
| P21 spatial l16 | 0.04352 | 0.03549 | 0.752 | 0.659 | 0.716 |
| M1 spatial l20 | 0.04235 | 0.03431 | 0.795 | 0.719 | 0.771 |
| P22 joint | 0.04235 | **0.03256** | 0.795 | **0.788** | 0.821 |

P22 改善了 high-error 事件的 r128 coverage 和 tail CRPS，但 high-error
events 的 r128 coverage90 仍只有 0.788，距离 0.9 明显不足；r64 的 q95 几乎
等同 M1。`root spread-skill` r128 从 P21 的 0.458 提高到 P22 的 0.698，
但仍小于 1，说明尾部方差仍不足。完整数据：
[p22_tail.json](data/p22_tail.json)。

## 8. 稳定性与下一阶段条件

### 8.1 稳定性

calibration bootstrap 结果见 4.4：

- raw regional 最优家族为 M5（100% bootstrap），但相对 M1 的 S 仅低
  1.62e-5；
- M5 的 l64 权重 median 0.025、IQR [0, 0.050]，nonzero frequency 0.589；
  global weight median 0.075、IQR [0.050, 0.100]，nonzero frequency 0.915；
  长距离权重并非稳定正值；
- M1 的最优 length 在 l16/l20 之间切换（bootstrap nonzero frequency
  0.623/0.343），single-scale 参考本身也存在 length instability；
- simplicity preference 2-basis M1 与 raw 5-basis M5 的独立 S_regional
  差距极小；signed composite 上 M5 才有更清晰的独立收益。

### 8.2 Independent 结论

- P22 joint 的 regional S 0.020951 优于 M1 l20 的 0.020977，
  95% CI 不含 0；但相对 P2.1 spatial l16 的 0.020966，差值 95% CI 跨 0。
  因此“多尺度 > 充分调优单尺度”的结论对单尺度 length choice 敏感；
- signed composite 相对 M1 和 P2.1 l16 的 95% CI 均不含 0，但幅度只有
  约 0.6%–1.2%；15 个 signed item 的改善方向不一致（Holm 10/15 与
  7/15 项显著）；
- P22 把 r128 coverage90 从 P2.1 l16 的 0.849 提到 0.924，spread-skill
  0.458 提到 0.698，但 high-error r128 coverage90 仍只有 0.788；
- regional mean 与 signed projection 的方差分解呈现 trade-off：P22 在
  r128 增大 regional mean 方差、降低 signed projection decoder variance。
- variance-matched global 控制下，spatial 的 regional CRPS 反而略差
  （约 2e-5–1e-4），但 signed CRPS 显著更低、signed coverage 更高、
  signed pvar 更大；这说明有限相关结构的主要优势在 signed projection，
  而不是区域均值边际 CRPS。

### 8.3 下一阶段判断

本轮没有满足“多尺度相对充分调优单尺度有稳定、显著且幅度可观的
regional 收益，并且长距离成分权重稳定为正”的强条件：

- regional 收益只有在与 l20 M1 比较时显著，且幅度约 0.13% 相对；
- 与 P2.1 l16 比较时 regional 差异 CI 跨 0；
- l64 权重不是稳定正值；
- r128 高误差事件覆盖仍明显不足。

因此**不建议**直接进入大规模 input-dependent backbone 训练或全面
input-dependent 相关结构学习。high/low intensity 与 lead 交互虽然方向
不一致，但部分交互显著（例如 r128 high-low difference 的 95% CI
[8.56e-5, 6.41e-4]）；下一阶段更合适的是**低成本条件化权重模型**
（按历史强度、lead 或两者交互选择/调节空间 basis 权重），并先在
calibration/independent 上单独验证，再决定是否扩大 backbone。

P2.2 的结论仍是 development validation；test split 未使用。

## 9. 限制、测试与记录

### 9.1 限制

- signed 辅助标准只在 19 个 calibration regional shortlist 上搜索，不是
  1798 个候选的全网格；因此 S_joint 的选择范围是受限的，已记录；
- M2/M3 的 independent signed full 未运行（只有 independent event metrics
  和 calibration signed shortlist）；最终入选的 M1/P22 joint 有完整
  independent signed；
- M0/P21 使用历史 P2.0/P2.1 结果作为 reference，未在 P2.2 config path
  下重跑；audit 显示 event/signed mean parity 的来源差异已在 P2.2 修复；
- P2.2 calibration 的 signed/coverage 不是对每个候选计算；主选择使用
  regional S，signed 只用于短名单；
- 所有 independent 结果仍是 development validation；test split 未使用。

### 9.2 测试

新增 `test_multiscale_noise.py`，覆盖：

- simplex 权重 validation 与 legacy rho/长度转换；
- independent/finite/global basis 方差线性组合；
- multi-scale sampling 的 private RNG 隔离；
- config path 下 event/signed mean projection 等价性由 smoke 验证。

当前完整测试：**104 passed**。
