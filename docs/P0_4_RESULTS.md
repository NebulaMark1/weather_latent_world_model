# P0.4 精确区域概率评估与空间相关性诊断（128 windows）

本文件记录 P0.4 的首轮结果。设置与 P0.1 一致：官方 staged val 的同一批
128 windows、MC=20、seed=0、batch=2、AMP；事件级 bootstrap 使用 batch=1、
MC=20，在尺度 r=[8,32,64] 上逐 event 聚合后做 5000 次 paired bootstrap。
这一批 128 windows 覆盖 114 个事件；部分指标在少数 event 上因有效区域为空而
缺失，实际配对 event 数为 112–114。
完整 JSON/CSV 在 `outputs/p0-diagnostics/`（不进入 git），主要图复制到
`docs/figures/`。

## 1. Analytic Gaussian-mixture regional metrics

实现采用：

`mu_s_R = sum_i(mu_s_i)/N_R`，
`var_s_R = sum_i(exp(logvar_s_i))/N_R^2`，
区域分布为 `F_R(y)=mean_s NormalCDF(y; mu_s_R, var_s_R)`。

- 区域方差直接由像素方差求和得到，**不对区域聚合后的 logvar 复用像素
  [-10, 5] clamp**；analytic 计算使用独立的 `1e-30` variance floor；
- mixture quantile 用向量化 bisection（默认 60 次）；
- NLL 沿用以原始 pixel mixture NLL 一致的“省略 `0.5 log(2π)`”口径；
- S=1 与 `gaussian_crps` 一致性、已知混合分布数值 CRPS、CDF/分位数测试通过；
- 旧 empirical ensemble 指标继续保留在 `regional` 中。

注：本轮 analytic mixture 只对 full 类别运行（`--analytic-categories full`）；
`strong_echo*` 类别表使用保留的 empirical regional 指标；evaluator 已支持
`--analytic-categories` 指定历史 strong_echo 类别，后续可补充。

### 1.1 Analytic coverage、宽度和 spread-skill

下表为全区域（full）overall；`coverage_emp` 是同一次运行中的旧 empirical
ensemble coverage，便于比较。

| model | r | analytic cov90 | empirical cov90 | analytic width90 | analytic CRPS | spread-skill | latent fraction mean | latent fraction ratio-of-means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage B | 1 | 0.9113 | 0.8723 | 0.2137 | 0.04095 | 0.7754 | 0.00386 | 0.00313 |
| Stage B | 8 | 0.4081 | 0.3568 | 0.0297 | 0.04416 | 0.1153 | 0.1201 | 0.1430 |
| Stage B | 32 | 0.1346 | 0.1187 | 0.00987 | 0.03773 | 0.0515 | 0.3435 | 0.4558 |
| Stage B | 64 | 0.0699 | 0.0609 | 0.00581 | 0.03313 | 0.0353 | 0.4338 | 0.5991 |
| Stage C | 1 | 0.9379 | 0.9067 | 0.2032 | 0.03414 | 0.8914 | 0.00649 | 0.00572 |
| Stage C | 8 | 0.4798 | 0.4299 | 0.0299 | 0.03440 | 0.1458 | 0.1923 | 0.2430 |
| Stage C | 32 | 0.2595 | 0.2284 | 0.0120 | 0.02497 | 0.0876 | 0.5142 | 0.6853 |
| Stage C | 64 | 0.2061 | 0.1821 | 0.00815 | 0.01932 | 0.0748 | 0.6510 | 0.8268 |
| C-no-loading | 1 | 0.9303 | 0.8998 | 0.1983 | 0.03468 | 0.8584 | 0.00538 | 0.00469 |
| C-no-loading | 8 | 0.4871 | 0.4374 | 0.0285 | 0.03505 | 0.1361 | 0.1525 | 0.2019 |
| C-no-loading | 32 | 0.2380 | 0.2098 | 0.01015 | 0.02615 | 0.0709 | 0.3832 | 0.5748 |
| C-no-loading | 64 | 0.1648 | 0.1429 | 0.00614 | 0.02078 | 0.0530 | 0.4771 | 0.6985 |

![Analytic regional curves](figures/p04_analytic_curves_full_128.png)

要点：

- analytic 与 empirical coverage 都显示 r=1 接近 nominal；r=4 开始迅速下降，
  r=64 只有 0.07–0.21，确认区域预测严重过度自信，不是采样估计造成的假象。
- Stage C 的 analytic coverage、CRPS 和 spread-skill 都优于 Stage B；
  C-no-loading 介于两者之间，r=64 的 CRPS 略高于 C。
- `mean(latent/total)` 与 `mean(latent)/mean(total)` 差异很大。例如 C r=64 为
  0.651 与 0.827，B 为 0.434 与 0.599；两者必须分别保存，不能用单个
  “latent fraction” 混淆。
- analytic mixture NLL 在 r=64 极大（C 约 797、B 约 994），因为区域均值方差
  很小而实际误差远超模型方差；它是有用的过度自信诊断，但不适合作为唯一
  模型选择指标。

### 1.2 PIT histogram

![PIT histograms](figures/p04_pit_full_r8_r64.png)

PIT 在 r=8 已经明显偏离 uniform，r=64 呈强烈 U 形/两端堆积；说明大量观测
落在预测分布尾部之外。完整 histogram 计数在 `pit_histogram.csv` 和 evaluator
JSON 的 `regional_analytic.*.pit_hist` 中。

### 1.3 历史观测 strong_echo 与未来 target strong_echo

新增：

- `strong_echo_history`：最后一个历史 VIL 帧超过阈值（输入 mask 有效）；
- `strong_echo_history_any`：任意历史 VIL 帧超过阈值；
- 原 `strong_echo` 保留为未来 true target 阈值筛选的诊断，不作为无条件校准
  结果解释。

r=64 的 empirical regional 结果：

| model | category | MSE | CRPS | coverage 0.9 | latent fraction mean | latent fraction ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stage B | strong_echo | 0.1585 | 0.3684 | 0.0013 | 0.1949 | 0.0277 |
| Stage B | strong_echo_history | 0.02128 | 0.1044 | 0.1439 | 0.2158 | 0.0341 |
| Stage B | strong_echo_history_any | 0.01259 | 0.07076 | 0.1829 | 0.3095 | 0.0323 |
| Stage C | strong_echo | 0.1065 | 0.2715 | 0.0142 | 0.3616 | 0.0557 |
| Stage C | strong_echo_history | 0.01191 | 0.06915 | 0.2118 | 0.3591 | 0.0623 |
| Stage C | strong_echo_history_any | 0.00725 | 0.04680 | 0.2367 | 0.4547 | 0.0671 |
| C-no-loading | strong_echo | 0.1049 | 0.2647 | 0.0204 | 0.2693 | 0.0398 |
| C-no-loading | strong_echo_history | 0.01297 | 0.07357 | 0.2008 | 0.2824 | 0.0453 |
| C-no-loading | strong_echo_history_any | 0.00783 | 0.04955 | 0.2253 | 0.3637 | 0.0452 |

未来 target 定义的 strong_echo coverage 只有 0.001–0.020，证明该选择本身
造成了极端条件偏差；历史观测定义的 strong_echo coverage 更接近但仍有明显
差距。历史定义下 C 的 coverage/CRPS 优于 B；C 与 C-no-loading 的差异较小，
strong_echo_history 的 C MSE 低于 C-no-loading。

## 2. C intervention 区域概率结果

### 2.1 r=64 full-region 结果

| mode | MSE | spread-skill | analytic CRPS | analytic coverage 0.9 | analytic width 0.9 | latent fraction mean | latent fraction ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 0.001782 | 0.0748 | 0.01932 | 0.2061 | 0.00815 | 0.6510 | 0.8268 |
| global_mean_only | 0.001784 | 0.0583 | 0.01956 | 0.1739 | 0.00645 | 0.5084 | 0.7148 |
| local_mean_only | 0.001801 | 0.0574 | 0.01972 | 0.1705 | 0.00628 | 0.5295 | 0.7106 |
| all_mean | 0.001802 | 0.0309 | 0.02013 | 0.1249 | 0.00356 | 0 | 0 |

![Stage C intervention analytic curves](figures/p04_c_intervention_analytic_full_128.png)

### 2.2 Paired event-level bootstrap（128 windows，5000 次）

符号约定：`delta = first - second`；MSE/CRPS/NLL 越低越好，coverage/spread-skill
越高通常越好（但都不是唯一标准）。

**C 相对 C-no-loading：**

| metric | mean delta | 95% CI |
| --- | ---: | ---: |
| ensemble CRPS | -0.000458 | [-0.000670, -0.000258] |
| MSE | -0.000304 | [-0.000397, -0.000221] |
| analytic CRPS r=64 | -0.001359 | [-0.001768, -0.000959] |
| analytic coverage 0.9 r=64 | +0.0385 | [0.0264, 0.0505] |
| spread-skill r=64 | +0.0276 | [0.0234, 0.0319] |
| latent fraction ratio r=64 | +0.128 | [0.104, 0.139] |
| mixture NLL | -0.0189 | [-0.0454, 0.0128] |

**C global_mean_only 相对 C normal：**

| metric | mean delta | 95% CI |
| --- | ---: | ---: |
| mixture NLL | +0.00825 | [0.00393, 0.01373] |
| analytic CRPS r=64 | +0.000250 | [0.000209, 0.000299] |
| analytic coverage 0.9 r=64 | -0.0300 | [-0.0329, -0.0272] |
| spread-skill r=64 | -0.0195 | [-0.0210, -0.0180] |
| latent fraction ratio r=64 | -0.108 | [-0.116, -0.101] |
| MSE | +3.7e-6 | [-4.3e-9, 8.4e-6] |

- C 相对 no-loading 的 regional CRPS、MSE、coverage、spread-skill 改善在 event-level
  bootstrap 下显著；mixture NLL 的置信区间跨 0。
- 固定 global sampling 显著恶化 NLL、regional CRPS、coverage 和 spread-skill，
  但 overall MSE 差异不显著；目前证据支持 global factor 主要贡献概率/不确定性，
  而不是中心点预测。
- 固定 local sampling 的恶化更大：NLL delta +0.0264 [0.0121, 0.0454]，
  analytic CRPS r=64 +0.000384，coverage r=64 -0.0322；全部固定时 NLL
  delta +0.0442，coverage r=64 -0.0758。

## 3. Spatial dependence destruction control

对 C normal 的 ensemble fields 在每个空间位置独立打乱成员对应关系，保留每个
像素的边缘分布，重复 seed=1/2/3：

| quantity | original | shuffled mean (3 seeds) |
| --- | ---: | ---: |
| r=64 ensemble CRPS | 0.019354 | 0.020028 |
| r=64 coverage 0.9 | 0.1821 | 0.1095 |
| r=64 sample regional variance | 9.90e-6 | 1.65e-6 |
| normalized Variogram all | 0.030749 | 0.030809 |
| max per-pixel CRPS diff | — | 2.4e-7 |
| max per-pixel sample-mean diff | — | 2.4e-7 |

- 单像素 empirical CRPS 和 sample mean 基本完全不变（仅有浮点误差）；
- regional CRPS 变差、coverage 下降、区域 sample variance 大幅下降，
  说明跨像素 ensemble 空间相关性对区域概率指标有实质影响；
- 该操作破坏**所有**输出空间依赖，不能单独归因于 global latent；它只作为
  “空间相关性是否重要”的 evaluation-only 对照。

## 4. 结论与下一步

1. analytic mixture 与 empirical 结果一致地确认了区域尺度上的过度自信；
   不能再用 empirical ensemble 采样噪声解释先前 coverage 崩塌。
2. C 相对 C-no-loading 的区域 CRPS/MSE/coverage/spread-skill 改善已有
   event-level 统计支持（NLL 例外）；但 C 本身离 nominal coverage 仍很远。
3. global sampling 对 regional CRPS/coverage 有可测贡献，但对中心 MSE 的
   证据较弱；local sampling 的作用更大。两个 latent 都需要保留并继续区分。
4. `mean(latent/total)` 与 `mean(latent)/mean(total)` 必须同时报告；在区域/
   strong_echo 条件下两者可相差很大。
5. 下一步按计划推进 P1 A2、P1.5 multi-scale probabilistic supervision 和
   P2/P3 partial-observation/cross-region update；重点验证区域不确定性表示
   是否能转化为更好的观测更新。

## 5. 可复核入口

- 正常模型 analytic/spread-skill：
  - `outputs/p0-diagnostics/p04_normal128/analytic_summary.csv`
  - `outputs/p0-diagnostics/p04_normal128/regional_summary.csv`
  - `outputs/p0-diagnostics/p04_normal128/pit_histogram.csv`
- C interventions：
  - `outputs/p0-diagnostics/p04_c_interventions128/`
- event-level bootstrap：
  - `outputs/p0-diagnostics/bootstrap/*_summary.csv`
  - `outputs/p0-diagnostics/bootstrap/*_paired.csv`
- 运行脚本：
  - `scripts/evaluate_probabilistic.py --analytic-regional`
  - `scripts/evaluate_event_metrics.py`
  - `scripts/paired_event_bootstrap.py`
  - `scripts/summarize_analytic.py`
  - `scripts/summarize_regional.py`
- 当前测试：**85 个 pytest 通过**。
