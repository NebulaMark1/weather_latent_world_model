# P1 最终分析结果

日期：2026-12-19 晚  
状态：1344/1367/1368/1369/1370/1378 均已完成；本文件是当前 final analysis
快照。P2.0 frozen-backbone shared-noise 结果见 `P2_0_RESULTS.md`。

所有独立结果均基于 `independent_eval_windows_one_per_event.csv` 的 146 个
事件。4 个未来目标完全缺失的事件统一记为缺失，所有定量指标的有效事件数
为 **142**。所有数值均为事件等权平均；bootstrap 为 5000 次 paired event
bootstrap。

## 0. C 独立 event metrics（1378 已补齐）

| 模型 | MSE | mixture NLL | ensemble CRPS | r64 analytic CRPS | r128 analytic CRPS | r64 coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C original | 0.009229 | -2.0828 | 0.039835 | 0.026603 | 0.022470 | 0.1289 |
| C+regional | 0.008722 | -2.1322 | 0.039423 | 0.022733 | 0.017537 | 0.2178 |
| C-no-loading original | 0.008847 | -2.1791 | 0.038340 | 0.025058 | 0.019921 | 0.0831 |
| C-no-loading regional | 0.007809 | -2.9178 | 0.033162 | 0.018621 | 0.013821 | 0.2103 |
| C original global_mean_only | 0.009235 | -2.0610 | 0.039849 | 0.026929 | 0.022862 | 0.1061 |
| C+regional global_mean_only | 0.008726 | -2.0978 | 0.039450 | 0.023837 | 0.018740 | 0.1292 |

C-no-loading regional 的 NLL、MSE、ensemble CRPS 和区域 CRPS 都是当前 C 组
最好的；其 coverage 与 C+regional 接近。该结果来自 best epoch=16 的
checkpoint，独立 event metrics 和 signed projections 已在 1378 完成。

## 1. Global sampling interaction bootstrap

定义：

```text
interaction_sampling =
  (C_region_meanonly - C_region_normal)
  - (C_original_meanonly - C_original_normal)
```

正值表示 regional supervision 增强了正常 global sampling 的收益（对于越低越好
的指标）。完整结果：

- [sampling event metrics](data/p1_sampling_interaction_event_metrics.csv)
- [sampling signed composite](data/p1_sampling_interaction_signed_composite.csv)

主要指标：

| metric | n | original sampling effect | regional sampling effect | interaction | 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| mixture_nll | 142 | 0.021765 | 0.034390 | **0.012626** | [0.000297, 0.026443] |
| mse | 142 | 5.63e-6 | 4.45e-6 | -1.18e-6 | [-1.19e-5, 1.03e-5] |
| crps_ensemble | 142 | 1.41e-5 | 2.70e-5 | 1.28e-5 | [-2.35e-5, 4.82e-5] |
| analytic_crps_r8 | 142 | 0.0001370 | 0.0006332 | **0.0004962** | [0.0004242, 0.0005713] |
| analytic_crps_r16 | 142 | 0.0002026 | 0.0008298 | **0.0006272** | [0.0005491, 0.0007097] |
| analytic_crps_r32 | 142 | 0.0002616 | 0.0009824 | **0.0007208** | [0.0006365, 0.0008102] |
| analytic_crps_r64 | 142 | 0.0003258 | 0.0011031 | **0.0007772** | [0.0006823, 0.0008733] |
| analytic_crps_r128 | 142 | 0.0003916 | 0.0012031 | **0.0008115** | [0.0007009, 0.0009281] |
| analytic_coverage_0.9_r64 | 142 | -0.02281 | -0.08859 | -0.06578 | [-0.07179, -0.05957] |
| analytic_coverage_0.9_r128 | 142 | -0.03319 | -0.15163 | -0.11844 | [-0.13374, -0.10316] |
| analytic_predictive_variance_r64 | 142 | -5.28e-6 | -4.31e-5 | -3.78e-5 | [-4.22e-5, -3.37e-5] |
| signed_composite_analytic_crps | 142 | 5.64e-5 | 0.0002180 | **0.0001616** | [0.0001455, 0.0001797] |

结论：

- 对 NLL 和所有尺度的 analytic CRPS，global sampling interaction 为正且 CI 不
  跨 0；regional supervision 使得 global sampling 的价值更大；
- coverage 的 interaction 为负，即去掉 global sampling 时 regional 模型 coverage
  下降更多；
- predictive variance 的 interaction 同为负，说明 global sampling 在 regional
  模型上贡献了更多的空间方差；
- MSE 和 ensemble CRPS 的 CI 跨 0，不能宣称 sampling interaction 已显著改善
  逐像素指标。

## 2. 跨模型直接比较（signed projections）

### 2.1 Signed composite 绝对值

所有模型均为 target-valid 142 事件；括号内为事件 bootstrap 95% CI。

| model | signed composite | 95% CI |
| --- | ---: | --- |
| C original | 0.018994 | [0.017643, 0.020442] |
| C+regional | 0.018830 | [0.017390, 0.020276] |
| C-no-loading original | 0.019127 | [0.017714, 0.020537] |
| C-no-loading regional | 0.017034 | [0.015645, 0.018501] |
| A2 rho=0 | 0.018465 | [0.017001, 0.019944] |
| A2 rho=0.25 | 0.017493 | [0.016073, 0.018959] |
| A2 rho=0.5 | 0.017334 | [0.015927, 0.018778] |

### 2.2 指定配对差值（first - second）

| pair | delta | 95% CI |
| --- | ---: | --- |
| C+regional - A2 rho=0.5 | +0.0014956 | [0.0012858, 0.0017359] |
| C+regional - A2 rho=0.25 | +0.0013371 | [0.0011376, 0.0015709] |
| C original - A2 rho=0.5 | +0.0016600 | [0.0014393, 0.0019064] |
| C-no-loading original - A2 rho=0.5 | +0.0017930 | [0.0015826, 0.0020000] |
| C-no-loading regional - A2 rho=0.5 | -0.0003000 | [-0.0004732, -0.0001024] |
| C original - C+regional | +0.0001644 | [-0.0000214, 0.0003433] |
| C+regional - C-no-loading regional | +0.0017957 | [0.0015319, 0.0020349] |

结论：A2 rho=0.5 的 signed composite 明显低于 C original、C+regional、
C-no-loading original；但 C-no-loading regional 比 A2 rho=0.5 更低，
差值 CI 不跨 0。C+regional 相对 C original 的 mean directional composite
有小幅改善，但 CI 跨 0；C-no-loading regional 比 C+regional 更好。

### 2.3 三个方向、五个尺度的完整 signed analytic CRPS

完整明细文件：
[p1_cross_model_signed_crps_means.csv](data/p1_cross_model_signed_crps_means.csv)。

| direction | scale | C orig | C+reg | C-no-load orig | C-no-load reg | A2 0 | A2 .25 | A2 .5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left_minus_right | 8 | 0.016233 | 0.016989 | 0.015817 | 0.015139 | 0.015440 | 0.015576 | 0.015800 |
| top_minus_bottom | 8 | 0.017171 | 0.016946 | 0.016320 | 0.015002 | 0.015340 | 0.015460 | 0.015670 |
| center_minus_surround | 8 | 0.009355 | 0.009274 | 0.008921 | 0.007779 | 0.007880 | 0.007730 | 0.007620 |
| left_minus_right | 16 | 0.021702 | 0.022162 | 0.021675 | 0.020482 | 0.021360 | 0.021210 | 0.021260 |
| top_minus_bottom | 16 | 0.021532 | 0.021294 | 0.021426 | 0.019438 | 0.020350 | 0.020230 | 0.020300 |
| center_minus_surround | 16 | 0.013117 | 0.013323 | 0.012499 | 0.011566 | 0.011800 | 0.011940 | 0.012150 |
| left_minus_right | 32 | 0.024450 | 0.024650 | 0.025130 | 0.022864 | 0.024780 | 0.023590 | 0.023220 |
| top_minus_bottom | 32 | 0.023722 | 0.023121 | 0.024128 | 0.021101 | 0.023010 | 0.022010 | 0.021710 |
| center_minus_surround | 32 | 0.016552 | 0.016544 | 0.016488 | 0.015139 | 0.015890 | 0.015750 | 0.015770 |
| left_minus_right | 64 | 0.023667 | 0.023651 | 0.024601 | 0.021776 | 0.024340 | 0.021990 | 0.021461 |
| top_minus_bottom | 64 | 0.022908 | 0.021943 | 0.022876 | 0.019677 | 0.022350 | 0.020410 | 0.019933 |
| center_minus_surround | 64 | 0.017840 | 0.017550 | 0.018267 | 0.016157 | 0.017770 | 0.016840 | 0.016557 |
| left_minus_right | 128 | 0.020494 | 0.020201 | 0.021837 | 0.018229 | 0.020900 | 0.018070 | 0.017693 |
| top_minus_bottom | 128 | 0.019664 | 0.018193 | 0.019821 | 0.016274 | 0.018820 | 0.016400 | 0.016048 |
| center_minus_surround | 128 | 0.016506 | 0.016620 | 0.017076 | 0.014900 | 0.016940 | 0.015180 | 0.014816 |

所有配对（包含每个方向/尺度的 CRPS）的差值及 95% CI 在
[p1_cross_model_signed_pairwise.csv](data/p1_cross_model_signed_pairwise.csv)。

## 3. 预测均值与不确定性贡献

完整表：
[p1_signed_mean_uncertainty.csv](data/p1_signed_mean_uncertainty.csv)
（135 行；9 个模型/条件 × 3 方向 × 5 尺度）。

下表给出 r64/r128 的 C original、C+regional、A2 rho=0.5；单位为 VIL
（0–1）空间投影：

| model | direction | scale | mean MAE | mean MSE | mean CRPS | mean pred var | mean cov90 | MAE - CRPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C original | left_minus_right | 64 | 0.025667 | 0.002235 | 0.023667 | 2.51e-5 | 0.3121 | 0.002000 |
| C original | left_minus_right | 128 | 0.021963 | 0.001552 | 0.020494 | 1.24e-5 | 0.2239 | 0.001470 |
| C+regional | left_minus_right | 64 | 0.026152 | 0.002267 | 0.023651 | 4.36e-5 | 0.3429 | 0.002502 |
| C+regional | left_minus_right | 128 | 0.022330 | 0.001566 | 0.020201 | 3.14e-5 | 0.2781 | 0.002129 |
| A2 rho=0.5 | left_minus_right | 64 | 0.025366 | 0.002202 | 0.021461 | 3.42e-4 | 0.5880 | 0.003905 |
| A2 rho=0.5 | left_minus_right | 128 | 0.021469 | 0.001444 | 0.017693 | 4.42e-4 | 0.6581 | 0.003775 |

`MAE - analytic CRPS` 在所有模型/方向/尺度上均为正。C+regional 相比 C original
在部分方向/尺度上的 MAE 变差，但 CRPS 改善、预测方差增加（例如 left r64/r128），
因此增益不能简单归因于均值预测改善，而包含不确定性/协方差项贡献。

## 4. Spread-skill 补充统计

完整表：[p1_spread_skill_summary.csv](data/p1_spread_skill_summary.csv)。
这里同时报告：

- 逐事件 analytic spread-skill 的算术平均；
- 逐事件 analytic spread-skill 的中位数；
- `sqrt(mean(predictive_variance) / mean(MSE))`。

代表性尺度：

| model | scale | mean event ratio | median event ratio | root-mean ratio |
| --- | ---: | ---: | ---: | ---: |
| C original | 64 | 0.1054 | 0.1070 | 0.0711 |
| C original | 128 | 0.1024 | 0.1022 | 0.0581 |
| C+regional | 64 | 0.2320 | 0.2344 | 0.1493 |
| C+regional | 128 | 0.3000 | 0.2911 | 0.1545 |
| A2 rho=0 | 128 | 0.0350 | 0.0340 | 0.0164 |
| A2 rho=0.25 | 64 | 1.210 | 1.200 | 0.773 |
| A2 rho=0.25 | 128 | 1.909 | 1.883 | 0.931 |
| A2 rho=0.5 | 64 | 1.710 | 1.697 | 1.092 |
| A2 rho=0.5 | 128 | 2.699 | 2.663 | 1.317 |

低误差事件会放大算术平均。A2 rho=0.5 的 r128 逐事件均值达到 2.699，但
root-of-mean ratio 为 1.317；rho=0.25 的 r128 逐事件均值 1.909，但
root-of-mean ratio 0.931，说明不能只用算术平均判断过离散。

## 5. 训练配置与已知稳定性限制

所有模型均使用 `dev_scale1254`，best checkpoint 按 validation NLL 选择。

| model | best epoch | early stop / final epoch | best global_step | final global_step |
| --- | ---: | ---: | ---: | ---: |
| A2 | 12 | 18 | 11,292 | 16,938 |
| C original | 2 | 8 | 3,762 | 15,048 |
| C+regional | 2 | 8 | 3,762 | 15,048 |
| C-no-loading original | 3 | 9 | 5,643 | 16,929 |
| C-no-loading regional | 16 | 20 | 30,096 | 37,620 |

说明：

- A2 是确定性 latent + Gaussian decoder，训练相对稳定；
- C original/regional 的 best epoch 都是 2，随后 6 个 epoch 无改善并 early
  stop；C-no-loading original 的 best epoch 是 3；这些模型的独立评价 checkpoint
  是较早的验证快照；
- C 系列使用 batch=2、MC=2；A2 使用 batch=4、MC=1。C 每 epoch 约 1,881 个
  optimizer step，A2 约 941 个，训练预算并不完全等价；
- 旧 C 运行存在 validation NLL 波动、AMP scaler backoff；旧日志没有单独记录
  每次 AMP skipped optimizer step，因此 global_step 是当前可得的最佳步数
  记录，不能替代严格的有效更新计数；
- C-no-loading regional 训练到 epoch 20，best epoch 16，是 C 系列中唯一跑到
  完整预算的 regional 训练；其独立评价已在 job 1378 完成。

## 6. Architecture interaction bootstrap

定义（与 sampling interaction 独立）：

```text
interaction_architecture =
  (C_region - C_original) - (Noload_region - Noload_original)
```

事件指标完整表：
[p1_architecture_interaction_event_metrics.csv](data/p1_architecture_interaction_event_metrics.csv)；
signed composite：
[p1_architecture_interaction_signed_composite.csv](data/p1_architecture_interaction_signed_composite.csv)。

| metric | C regional effect | no-load regional effect | architecture interaction | 95% CI |
| --- | ---: | ---: | ---: | --- |
| mixture_nll | -0.049407 | -0.73862 | **0.68921** | [0.054452, 1.6119] |
| mse | -0.00050771 | -0.0010382 | 0.00053047 | [-0.00045966, 0.0013596] |
| crps_ensemble | -0.00041193 | -0.005178 | **0.0047661** | [0.0028958, 0.0064021] |
| analytic_crps_r8 | -0.0015006 | -0.0072727 | **0.0057721** | [0.0034397, 0.0076848] |
| analytic_crps_r32 | -0.0029859 | -0.0068900 | **0.0039041** | [0.0015202, 0.0059477] |
| analytic_crps_r64 | -0.0038693 | -0.0064368 | 0.0025674 | [-0.0000433, 0.0047351] |
| analytic_crps_r128 | -0.0049332 | -0.0060992 | 0.0011661 | [-0.0017577, 0.0037512] |
| analytic_coverage_0.9_r64 | +0.088877 | +0.12722 | -0.038341 | [-0.053789, -0.022717] |
| analytic_predictive_variance_r64 | +3.99e-5 | +1.52e-5 | **+2.47e-5** | [2.08e-5, 2.86e-5] |
| signed_composite_analytic_crps | -0.00016439 | -0.0020931 | **0.0019287** | [0.0015418, 0.0022640] |

解释注意：对于越低越好的指标，正值表示 regional supervision 在
C-no-loading 架构中带来更大的改善（architecture interaction）。它与
sampling interaction 的符号解释不同：后者表示 regional supervision 改变
global sampling 本身的价值。

主要结论：

1. global sampling interaction 显著：regional supervision 使 normal global
   sampling 对 NLL、区域 CRPS、coverage 和 predictive variance 的价值更大；
   逐像素 MSE/ensemble CRPS 尚不显著。
2. architecture interaction 也显著：regional supervision 对 C-no-loading
   的改善大于对带 global loading 的 C；这解释了 C-no-loading regional 的
   独立结果为何明显更好。
3. C-no-loading regional 是当前 C 组中 event metrics 最好的，signed
   composite 为 0.017034，略优于 A2 rho=0.5 的 0.017334（paired delta
   -0.000300，95% CI [-0.000473, -0.000102]）。
4. A2 shared-noise 仍显著改善区域 coverage 和 signed composite，但大尺度
   spread-skill 过高；A2 rho=0.5 的 r128 root-of-mean ratio 为 1.317，
   不能只看 raw coverage。
5. `MAE - analytic CRPS` 在所有模型/方向/尺度上为正；C+regional 的部分 MAE
   并未改善而 CRPS 改善，说明不能把区域分数收益全部归因于预测均值。
6. 所有训练和评估任务已完成；`lambda_region` 未调整，没有启动 B、
   finite-mixture 或其他新架构训练。

## 7. Signed composite 的 G 诊断（P2.0 补充）

定义（对 3 个非均值方向 × 5 个尺度等权平均）：

```text
signed_composite_g =
  signed_composite_analytic_mae - signed_composite_analytic_crps
```

`G` 表示相对于以预测均值为确定性预测的概率分数收益；它不能直接解释为
协方差的因果贡献，因为 MAE 和 CRPS 都同时依赖均值误差和分布宽度。
逐事件差值 5000 次 paired bootstrap：
[p1_signed_composite_g_decomposition.csv](data/p1_signed_composite_g_decomposition.csv)。

| comparison | metric | first mean | second mean | delta (first-second) | 95% CI |
| --- | --- | ---: | ---: | ---: | --- |
| C+regional - C original | MAE | 0.021379 | 0.021412 | -0.0000333 | [-0.0002193, 0.0001535] |
| C+regional - C original | CRPS | 0.018830 | 0.018994 | -0.0001644 | [-0.0003413, 0.0000197] |
| C+regional - C original | G | 0.0025493 | 0.0024181 | **+0.0001311** | [0.0001095, 0.0001540] |
| C-no-loading regional - C-no-loading original | MAE | 0.019454 | 0.021506 | -0.0020524 | [-0.0023232, -0.0017230] |
| C-no-loading regional - C-no-loading original | CRPS | 0.017034 | 0.019127 | -0.0020931 | [-0.0023452, -0.0018075] |
| C-no-loading regional - C-no-loading original | G | 0.0024198 | 0.0023792 | +0.0000406 | [-0.0000211, 0.0001094] |
| C-no-loading regional - A2 rho=0.5 | MAE | 0.019454 | 0.020275 | -0.0008215 | [-0.0009897, -0.0006298] |
| C-no-loading regional - A2 rho=0.5 | CRPS | 0.017034 | 0.017334 | -0.0003000 | [-0.0004785, -0.0001121] |
| C-no-loading regional - A2 rho=0.5 | G | 0.0024198 | 0.0029413 | **-0.0005215** | [-0.0005818, -0.0004588] |
| C-no-loading regional - C+regional | MAE | 0.019454 | 0.021379 | -0.0019251 | [-0.0021926, -0.0016381] |
| C-no-loading regional - C+regional | CRPS | 0.017034 | 0.018830 | -0.0017957 | [-0.0020376, -0.0015512] |
| C-no-loading regional - C+regional | G | 0.0024198 | 0.0025493 | **-0.0001294** | [-0.0001895, -0.0000625] |

解读：

- C+regional 相对 C original 的 MAE/CRPS 点估计都改善，但各自 CI 跨 0；
  G 的改善 CI 不跨 0，说明相对均值基线的概率分数收益有改善；仍不能据此
  断言协方差估计变好。
- C-no-loading regional 相对其 original 的 MAE 和 CRPS 同时显著下降，G 无
  显著变化。
- C-no-loading regional 相对 A2 rho=0.5 的 MAE/CRPS 更低，但 G 也更低，
  说明 A2 相对均值的概率分数增益更高（部分来自更宽的预测分布）。
- C-no-loading regional 相对 C+regional 的 G 更低，CI 不跨 0。
