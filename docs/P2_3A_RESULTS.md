# P2.3A — Variance Matching Audit and Conditional Uncertainty Potential

日期：2026-12-20  
状态：P2.3A 完成。冻结 C-no-loading regional epoch16；未训练新模型，
未改 checkpoint，未访问 test split；所有结果均为 MC20 analytic diagnostic。

## 1. Scope

本阶段完成四件事：

1. 修复 P2.2 `calibrate_p22_variance_match.py` 的 masked mean 统计口径，
   加入数值断言和测试，并重新运行 variance-matched calibration、
   independent control 与 5000 次 event bootstrap。
2. 增加严格的逐区域 variance matching 诊断：对每个 rollout、lead、region
   计算 rho，再用该 rho 评价三个 signed projection。
3. 建立固定大小的候选库，计算 Fixed / Lead-only / Event-only /
   Event×lead-group Oracle Gap，并对候选库大小做敏感性分析。
4. 仅用 calibration 做 event-split CV，比较固定、lead、intensity、
   lead+intensity、regularized linear 和小型 MLP，锁定后应用于 independent。

## 2. Variance matching audit

### 2.1 Bug 与修正

P2.2 中 `terms["v0"].mean()`、`terms["v1_global"].mean()`、
`v1_spatial` 和 `latent_var.mean()` 没有应用 valid mask，只有 spatial total
predictive variance 应用了 mask。P2.3A 统一为先沿 MC 维平均，再对同一
valid mask 做 masked mean：

```python
def masked_mean(value, valid):
    valid = valid.to(dtype=value.dtype)
    return (value * valid).sum() / valid.sum().clamp_min(1)
```

同时加入：

- component sum 等于 total predictive variance；
- P2.1 l16 rho=0.5 下，matched global rho 必须位于 `[0, 0.5]`；
- 同一 calibration 上 matched mean predictive variance 等于 target；
- 全部有效、部分缺失、完全缺失 lead/region 的测试；
- 不使用 clamp 掩盖公式或统计口径错误。

旧结果原样保留：
[legacy variance match](data/p23a_legacy_p22_variance_match.csv)、
[legacy rho](data/p23a_legacy_p22_global_rho_match_by_scale.json)、
[legacy comparison](data/p23a_legacy_p22_variance_match_comparison.csv)。

P2.2 报告也已加入 correction note：
[P2_2_RESULTS.md](P2_2_RESULTS.md)。

修正前后的 matched global rho：

| scale | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2.2 old | 0.511298 | 0.456404 | 0.317483 | 0.146934 | 0.059907 |
| P2.3A corrected | 0.480484 | 0.429723 | 0.299268 | 0.138723 | 0.057114 |

component sum 最大数值误差 `9.31e-10`，matched rho 范围断言通过；
matched mean predictive variance 与 target 相等（最大残差约 `2.2e-19`）。
修正后的 calibration 数据：
[p23a_variance_match.csv](data/p23a_variance_match.csv)、
[p23a_variance_match.json](data/p23a_variance_match.json)。

### 2.2 修正后的 independent control 与 bootstrap

142 target-valid events，P2.1 spatial l16 rho=0.5 对 corrected
variance-matched global；负值表示 spatial 更好；5000 次 event bootstrap：

| scale | regional CRPS diff [95% CI] | signed CRPS diff [95% CI] | signed cov90 diff | signed pvar spatial/global |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +7.26e-7 [+5.27e-7, +9.54e-7] | -2.24e-4 [-2.55e-4, -1.92e-4] | +0.0366 | 0.000386 / 0.000270 |
| 16 | +2.70e-6 [+1.81e-6, +3.79e-6] | -1.23e-3 [-1.36e-3, -1.10e-3] | +0.1477 | 0.000574 / 0.000146 |
| 32 | +9.59e-6 [+5.07e-6, +1.46e-5] | -2.29e-3 [-2.54e-3, -2.05e-3] | +0.3008 | 0.001244 / 0.000144 |
| 64 | +3.08e-5 [+1.41e-5, +5.00e-5] | -2.51e-3 [-2.86e-3, -2.19e-3] | +0.4085 | 0.001475 / 0.000112 |
| 128 | +8.84e-5 [+3.60e-5, +1.51e-4] | -2.17e-3 [-2.57e-3, -1.81e-3] | +0.4417 | 0.000785 / 0.000065 |

与 P2.2 旧结果相比，regional CRPS 差异在 r8/r16 基本消失（旧 r8 为
`+2.33e-5`），r32–r128 仍为 global 略低；signed CRPS 优势、signed coverage
优势和 signed pvar 优势都保留。旧 P2.2 结论方向不变，但旧数值不再使用。
完整表：
[p23a_variance_match_comparison.csv](data/p23a_variance_match_comparison.csv)、
[p23a_variance_match_comparison.json](data/p23a_variance_match_comparison.json)。

## 3. Strict per-region variance matching

对每个 rollout component、lead、region 定义：

\[
\rho_{\mathrm{match}} =
\frac{V_{\mathrm{spatial}}-V_0}{V_{\mathrm{global},1}-V_0}.
\]

只使用预测 decoder conditional variance 和区域几何；不使用未来目标值。
分母 `|V_global1 - V0| <= 1e-12` 时标记为 bad，不 clamp：
本次独立集上 bad components = 0。rho 是逐 region 诊断参数，不是统一的
生成模型。

rho 分布（142 events；跨 event 的 rho_mean 汇总）：

| scale | mean | median | [q25, q75] | component range | bad |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.4805 | 0.4805 | [0.4805, 0.4805] | 0.4765–0.4990 | 0 |
| 16 | 0.4296 | 0.4295 | [0.4293, 0.4298] | 0.4029–0.4990 | 0 |
| 32 | 0.2979 | 0.2977 | [0.2964, 0.2991] | 0.2485–0.4990 | 0 |
| 64 | 0.1369 | 0.1358 | [0.1333, 0.1397] | 0.1049–0.4974 | 0 |
| 128 | 0.0522 | 0.0512 | [0.0485, 0.0554] | 0.0370–0.2531 | 0 |

Mean projection 一致性：

- component variance 最大误差 `7.45e-9`；
- analytic mixture CRPS 最大误差 `2.54e-9`。

Signed projection 比较（composite 三个方向平均，142 events）：

| scale | spatial signed CRPS | region-matched global | diff [95% CI] | signed cov90 diff |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.012528 | 0.012752 | -2.24e-4 [-2.55e-4, -1.92e-4] | +0.0366 |
| 16 | 0.015956 | 0.017183 | -1.23e-3 [-1.35e-3, -1.10e-3] | +0.1475 |
| 32 | 0.016805 | 0.019089 | -2.28e-3 [-2.52e-3, -2.03e-3] | +0.3000 |
| 64 | 0.015810 | 0.018310 | -2.50e-3 [-2.84e-3, -2.17e-3] | +0.4062 |
| 128 | 0.013446 | 0.015644 | -2.20e-3 [-2.60e-3, -1.83e-3] | +0.4449 |

结果与逐尺度 variance matching 几乎一致：逐 region 的 rho 重新分配并没有
消除 finite-correlation 对 signed projection 的优势。该实验只作为机制诊断，
不是可部署模型。完整数据：
[p23a_region_control_comparison.csv](data/p23a_region_control_comparison.csv)、
[p23a_region_control_comparison.json](data/p23a_region_control_comparison.json)、
[p23a_region_rho_summary.csv](data/p23a_region_rho_summary.csv)。

## 4. Target evaluation: M2/M3 signed and fair single-scale baseline

142 target-valid independent events。P2.2 的 M1 regional（l20 rho=.5）是
regional-selected baseline；P2.3A 增加 M1 joint（l16 rho=.625），它是
P2.2 calibration 上在同一个 joint objective 下选出的单尺度 baseline。

Event metrics（regional composite = mean r8/r32/r64）：

| model | regional CRPS composite | cov90 r16 | cov90 r32 | cov90 r128 |
| --- | ---: | ---: | ---: | ---: |
| P22_M1_regional | 0.020977 | 0.916 | 0.924 | 0.887 |
| P22_M1_joint (joint-selected single-scale) | 0.020990 | 0.928 | 0.928 | 0.873 |
| P22_M2 | 0.020965 | 0.923 | 0.925 | 0.897 |
| P22_M3 | 0.020970 | 0.917 | 0.922 | 0.909 |
| P22_M5_joint | **0.020951** | 0.912 | 0.913 | **0.924** |

Signed composite（3 directions × 5 scales）：

| model | signed CRPS | signed MAE | G | cov90 r16 | cov90 r128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P22_M1_regional | 0.015004 | 0.019454 | 0.004450 | 0.777 | 0.928 |
| P22_M1_joint | 0.014932 | 0.019454 | 0.004522 | 0.816 | 0.925 |
| P22_M2 | 0.014918 | 0.019454 | 0.004536 | 0.809 | 0.917 |
| P22_M3 | 0.014930 | 0.019454 | 0.004524 | 0.798 | 0.917 |
| P22_M5_joint | **0.014817** | 0.019454 | **0.004637** | **0.907** | 0.893 |

M2/M3 signed evaluation 已补齐：两者 signed CRPS 都低于 M1 regional，
但都高于 M5 joint；M2 略好于 M3。M1 joint 在同一 joint objective 下
优于 M1 regional（signed `0.014932` vs `0.015004`），但 M5 joint 相比
M1 joint 仍有 signed `-1.15e-4` 和 regional `-3.92e-5` 的独立集优势。
因此 P2.2 的 multiscale 结论不是由“双方使用不同选择目标”造成的。

完整表：
[p23a_target_event_summary.csv](data/p23a_target_event_summary.csv)、
[p23a_target_signed_summary.csv](data/p23a_target_signed_summary.csv)。

## 5. Oracle Gap

### 5.1 Candidate library

候选库固定为：

- independent 1 个；
- global rho 0.25/0.3/0.5 共 3 个；
- spatial length 4/8/12/16/20/24/32/64 × rho 0.25/0.5/0.75 共 24 个；
- P2.2 M1 joint、M2、M3、M5 regional、M5 joint 共 5 个；

主库共 **33** 个唯一 config（P2.2 M1 regional l20 rho=.5 是
spatial_l20_rho0.5 的 alias）。候选库敏感性使用同一控制网格的
17 / 25 / 33 三个大小。Oracle 使用 independent target 值选择候选，
只用于诊断，不是可部署预测。

### 5.2 Oracle gaps

Fixed best 是在 calibration 上按对应 objective 选出的固定候选。
主库结果（independent 142 events；Event×lead-group 为 4-lead groups）：

| objective | fixed best | fixed | lead-only | event-only | event×lead-group | gap lead | gap event | gap event×group |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regional | P22_M5_joint | 0.020164 | 0.020038 | 0.019795 | 0.019683 | 1.26e-4 | 3.69e-4 | 4.81e-4 |
| signed | spatial_l12_rho0.5 | 0.014845 | 0.014772 | 0.014751 | 0.014684 | 7.26e-5 | 9.40e-5 | 1.61e-4 |
| joint | P22_M5_joint | 0.988825 | 0.983996 | 0.978785 | 0.974270 | 4.83e-3 | 1.00e-2 | 1.46e-2 |

如果固定基线改为 fair single-scale P22_M1_joint，主库 Oracle gap 更大：
regional `5.09e-4`、signed `2.67e-4`、joint `1.87e-2`（均为
event×lead-group gap）。这说明 M5 joint 已经吸收了相当一部分
可适应的差距，但仍有 2.4% / 1.1% / 1.5% 的 composite gap。

候选库大小敏感性（Event×lead-group gap）：

| library size | regional | signed | joint |
| ---: | ---: | ---: | ---: |
| 17 | 3.79e-4 | 1.31e-4 | 1.08e-2 |
| 25 | 3.89e-4 | 1.34e-4 | 1.11e-2 |
| 33 | 4.81e-4 | 1.61e-4 | 1.46e-2 |

新增候选主要增加 event/event×lead-group oracle 的潜力，lead-only gap
几乎不变（regional `1.22e-4 → 1.26e-4`，signed `7.26e-5 → 7.26e-5`）；
这符合“候选库变大不会自动带来可部署 lead policy”的判断。

Per-scale Oracle gap（regional mean / signed composite，Event×lead-group）：

| scale | regional gap | signed gap |
| ---: | ---: | ---: |
| 8 | 2.38e-4 | 1.89e-4 |
| 16 | 3.75e-4 | 1.51e-4 |
| 32 | 5.89e-4 | 1.37e-4 |
| 64 | 7.77e-4 | 2.57e-4 |
| 128 | 9.90e-4 | 4.60e-4 |

r16/r32 的结构性 oracle gap 小于 r128；大尺度与 high-error 事件仍是
最主要的不确定性来源。

Selection transfer：

- 按 regional 在 calibration 选择候选，选中 P22_M5_joint；它在 independent
  上 regional `0.020164`、signed `0.014852`；
- 按 signed 在 calibration 选择候选，选中 spatial_l12_rho0.5；它在
  independent 上 signed `0.014845`、regional `0.020221`；
- regional selection 对 signed 的迁移只差约 `7.6e-6`，但 signed selection
  对 regional 的迁移差约 `5.7e-5`。两个目标的最优固定候选不完全相同，
  但差异很小。

数据：
[p23a_oracle_gaps.csv](data/p23a_oracle_gaps.csv)、
[p23a_oracle_by_scale.csv](data/p23a_oracle_by_scale.csv)、
[p23a_selection_transfer.csv](data/p23a_selection_transfer.csv)、
[p23a_oracle_summary.json](data/p23a_oracle_summary.json)。

## 6. Conditional predictability

### 6.1 Protocol and features

只使用 71 个 calibration events，5 个 event folds；同一个 fold 同时用于
固定基线选择的比较，避免 CV 中基线选择偏差。特征只用历史与当前预测：

- 历史 VIL mean/std/max（最后一个输入帧）；
- 历史强回波面积比例（VIL > 0.2）；
- 最近 4 帧相对前 4 帧的趋势；
- 相邻输入帧变化幅度；
- 当前 decoder sigma 的 event/lead 统计；
- forecast lead。

不使用未来真实 VIL、未来误差或事后 high-error 标签作为输入。
Ridge 的 alpha 仅在 calibration CV 内选择；小型 MLP 为固定
`hidden=32, alpha=0.01, max_iter=500`。方法为：固定、lead-only、
intensity-only、lead+intensity、regularized linear（预测候选 expected
loss）和小型 MLP。最终策略在全部 calibration 上重训后锁定到 independent。

### 6.2 CV 与 independent scores

| objective | method | calibration CV | independent |
| --- | --- | ---: | ---: |
| regional | fixed | 0.022232 | 0.020164 |
| regional | lead | 0.022130 | 0.020064 |
| regional | intensity | 0.022263 | 0.020285 |
| regional | lead+intensity | 0.023501 | 0.021445 |
| regional | ridge | **0.021911** | **0.020021** |
| regional | mlp | 0.022305 | 0.020134 |
| signed | fixed | 0.013767 | 0.014845 |
| signed | lead | 0.013727 | 0.014775 |
| signed | intensity | 0.013767 | 0.014845 |
| signed | lead+intensity | 0.014285 | 0.015405 |
| signed | ridge | **0.013716** | **0.014777** |
| signed | mlp | 0.013844 | 0.014858 |
| joint | fixed | 0.997055 | 0.988825 |
| joint | lead | 0.994739 | 0.985096 |
| joint | intensity | 0.997055 | 0.988825 |
| joint | lead+intensity | 1.044300 | 1.038330 |
| joint | ridge | **0.988957** | **0.983336** |
| joint | mlp | 1.002060 | 0.989980 |

Ridge 在三个 objective 上都选中 alpha=100。Lead-only 稳定改善；
intensity-only 基本不改善；lead+intensity 联合分组明显过拟合；
MLP 没有超过 lead/ridge，且在 signed 上变差。

### 6.3 Oracle Gap recovery

下表以对应 objective 的 fixed best 为固定基线，以 event×lead-group
oracle 为 gap 分母；正差值表示相对 fixed 改善。Bootstrap 为 2000 次
event resampling；Holm 覆盖 3 objectives × 5 conditional methods 共 15 项。

| objective | method | diff [95% CI] | recovered fraction | Holm p |
| --- | --- | ---: | ---: | ---: |
| regional | lead | +1.14e-4 [+5.85e-5, +1.75e-4] | 0.207 | 0.015 |
| regional | intensity | -1.00e-4 [-1.61e-4, -2.42e-5] | -0.252 | 0.077 |
| regional | lead+intensity | -1.46e-3 [-2.22e-3, -8.56e-4] | -2.66 | 0.015 |
| regional | ridge | +1.68e-4 [-4.79e-6, +3.85e-4] | 0.297 | 0.408 |
| regional | mlp | +3.72e-5 [-8.43e-5, +2.19e-4] | 0.062 | 1.000 |
| signed | lead | +6.93e-5 [+5.76e-5, +8.05e-5] | 0.432 | 0.015 |
| signed | intensity | 0 | 0 | 1.000 |
| signed | lead+intensity | -5.91e-4 [-7.85e-4, -4.10e-4] | -3.48 | 0.015 |
| signed | ridge | +7.25e-5 [+5.37e-5, +9.65e-5] | 0.420 | 0.015 |
| signed | mlp | -6.52e-6 [-3.52e-5, +2.61e-5] | -0.081 | 1.000 |
| joint | lead | +4.00e-3 [+2.56e-3, +5.52e-3] | 0.256 | 0.015 |
| joint | intensity | 0 | 0 | 1.000 |
| joint | lead+intensity | -5.47e-2 [-7.74e-2, -3.54e-2] | -3.40 | 0.015 |
| joint | ridge | +6.34e-3 [+1.97e-3, +1.16e-2] | 0.377 | 0.016 |
| joint | mlp | -1.14e-3 [-4.09e-3, +2.60e-3] | -0.079 | 1.000 |

结论：lead-only 和 ridge 都只能恢复约 20%–43% 的 listed Oracle Gap；
regional 的 ridge 改善在 Holm 后不显著；signed/joint 的 lead 与 ridge
显著但幅度仍远小于 oracle。MLP 和 lead+intensity 没有带来稳定收益。

### 6.4 Tail, lead, intensity, and weights

High-error subset（fixed regional r128 上四分位，36 events）：

| objective | fixed r128 regional | ridge r128 regional | fixed objective | ridge objective |
| --- | ---: | ---: | ---: | ---: |
| regional | 0.02536 | **0.02455** | 0.03857 | **0.03798** |
| signed | 0.02721 | **0.02636** | 0.02258 | **0.02248** |
| joint | 0.02536 | **0.02524** | 1.68309 | **1.66823** |

Lead group / intensity 交互：joint ridge 的收益主要集中在低强度、
lead 1–4；
低强度 lead 1–4 从 `0.4324` 降到 `0.4211`；高强度 lead 5–12 基本没有
改善（`1.2395 → 1.2433`，`1.6099 → 1.6114`）。这提示条件化收益不是
一种普遍的高强度改善；高强度/长 lead 仍是主要误差来源。

Per-scale（independent）：在 regional objective 下，ridge 改善
r16/r32/r128 的 regional CRPS（例如 r128 `0.010766 → 0.010430`），
但同一 policy 在 r16/r32 可能让 signed CRPS 变差（r16
`0.015578 → 0.015915`）。joint ridge 对 r128 的 regional/signed 都有
改善，但 r16/r32 的 signed CRPS 基本持平或轻微变差。完整表：
[p23a_conditional_by_scale.csv](data/p23a_conditional_by_scale.csv)。

条件化 basis 权重（ridge，independent，按 lead 平均）：

- regional：independent 从 lead 1 的 `0.620` 降到 lead 12 的 `0.336`；
  l16 从 `0.023` 上升到约 `0.20`；other finite（包括非 4/16/64 长度）
  从 `0.217` 上升到 `0.412`；global 权重始终很低。
- signed：independent 约 `0.45`；l4 从 lead 1 `0.352` 降到长 lead 的
  0；other finite 从 `0.042` 增加到约 `0.33`。
- ridge 的强度分组：regional high-intensity 使用更少 independent
  （`0.367` vs low `0.571`）、更多 l16/l64/other finite；signed 也显示
  high-intensity 更依赖 finite 结构。固定 signed baseline 是
  spatial_l12_rho0.5，其 canonical 权重为 independent `0.5` 和
  other finite `0.5`。

完整数据：
[p23a_conditional_bootstrap_holm.csv](data/p23a_conditional_bootstrap_holm.csv)、
[p23a_conditional_weights_by_lead.csv](data/p23a_conditional_weights_by_lead.csv)、
[p23a_conditional_weights_by_intensity.csv](data/p23a_conditional_weights_by_intensity.csv)、
[p23a_conditional_group_scores.csv](data/p23a_conditional_group_scores.csv)、
[p23a_conditional_high_error.csv](data/p23a_conditional_high_error.csv)。

## 7. Limitations

- Oracle Gap 的 analytic arrays 按 event/lead 等权汇总；P2.2 target event
  metrics 按有效 region 数加权，所以 Oracle 表的 fixed 绝对分数与 target
  event table 不完全同刻度；Oracle 结论只用于相对 gap 和选择迁移。
- 主候选库 33 个 config；敏感性只覆盖 17/25/33 三个控制大小，不是对
  1798 个 P2.2 calibration 候选的 Oracle。
- Conditional 只预测候选 expected loss，未做端到端 simplex 权重回归；
  MLP 规模小且固定；71 calibration events 的 CV 方差仍大。
- M2/M3 signed evaluation 为 3 signed directions × 5 scales；M1 joint
  signed target 含 mean，但 signed composite 只用 3 signed directions。
- Independent 使用 142 target-valid events；4 个完全缺失 target 的 event
  不进入 target table；Oracle/conditional 的 target-valid 口径相同。
- Oracle 用 independent target 选候选，只是诊断；conditional 锁定后
  才在 independent 上评估，未使用 test split。

## 8. Conclusion

1. Variance-matching bug 已修复并加入断言/测试。修正使 rho 系统性下降
   （r8 `0.511→0.480`，r128 `0.060→0.057`），但“finite correlation 的
   主要优势在 signed projection、不是 regional 边际 CRPS”的结论保持。
2. 严格逐区域 matching 的 r16–r128 signed 结果与逐尺度控制几乎一致，
   且 mean variance/CRPS 数值一致；没有发现逐区域 rho 能消除 finite
   correlation 对 signed 的优势。
3. 补齐 M2/M3 signed；在同一 joint objective 下选出的单尺度 M1 joint
   仍不如 M5 joint（signed `-1.15e-4`，regional `-3.92e-5`）。
4. Oracle Gap 存在但主要需要 event/lead 级适应：主库 Event×lead-group
   gap 约为 regional `4.81e-4`、signed `1.61e-4`、joint `1.46e-2`；
   lead-only 只能解释约 26% / 45% / 33%。大尺度 r128 的 gap 最大。
5. 低成本条件化只恢复约 20%–43% 的 listed gap；lead-only 与 ridge
   有效，MLP/联合强度分组不稳定。收益集中在低强度、早 lead；高强度、
   长 lead 与 high-error 事件仍不足。

因此不建议直接投入大规模 input-dependent backbone / 神经权重预测器；
更值得做的是**低维、可正则化的 lead/状态条件化 basis 权重**，同时扩大
calibration 事件数并单独解决 high-error 事件覆盖。下一步应把这个
条件化方案做成更受控的 P2.3B 实验，而不是继续扩大固定 kernel 网格。

测试：**108 passed**。
