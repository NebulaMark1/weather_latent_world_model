# P1 最终分析结果

日期：2026-12-19 晚  
状态：1344/1367/1368/1369/1370 已完成；**1378 仍排队**，因此 C-no-loading
regional 的独立结果和 architecture interaction 尚不能最终定稿。

所有独立结果均基于 `independent_eval_windows_one_per_event.csv` 的 146 个
事件。4 个未来目标完全缺失的事件统一记为缺失，所有定量指标的有效事件数
为 **142**。所有数值均为事件等权平均；bootstrap 为 5000 次 paired event
bootstrap。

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
| A2 rho=0 | 0.018465 | [0.017013, 0.020008] |
| A2 rho=0.25 | 0.017493 | [0.016056, 0.018936] |
| A2 rho=0.5 | 0.017334 | [0.015929, 0.018785] |

### 2.2 指定配对差值（first - second）

| pair | delta | 95% CI |
| --- | ---: | --- |
| C+regional - A2 rho=0.5 | +0.0014956 | [0.0012941, 0.0017345] |
| C+regional - A2 rho=0.25 | +0.0013371 | [0.0011364, 0.0015743] |
| C original - A2 rho=0.5 | +0.0016600 | [0.0014247, 0.0019009] |
| C-no-loading original - A2 rho=0.5 | +0.0017930 | [0.0015872, 0.0019958] |
| C original - C+regional | +0.0001644 | [-0.0000194, 0.0003430] |

结论：A2 的 signed composite 明显低于所有已完成的 C 变体；C+regional 相对
C original 的 mean directional composite 有小幅改善，但 CI 跨 0。
1378 完成后再补 C-no-loading regional vs A2 rho=0.5。

### 2.3 三个方向、五个尺度的完整 signed analytic CRPS

完整明细文件：
[p1_cross_model_signed_crps_means.csv](data/p1_cross_model_signed_crps_means.csv)。

| direction | scale | C orig | C+reg | C-no-load orig | A2 0 | A2 .25 | A2 .5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left_minus_right | 8 | 0.016233 | 0.016989 | 0.015817 | 0.015440 | 0.015576 | 0.015800 |
| top_minus_bottom | 8 | 0.017171 | 0.016946 | 0.016320 | 0.015340 | 0.015460 | 0.015670 |
| center_minus_surround | 8 | 0.009355 | 0.009274 | 0.008921 | 0.007880 | 0.007730 | 0.007620 |
| left_minus_right | 16 | 0.021702 | 0.022162 | 0.021675 | 0.021360 | 0.021210 | 0.021260 |
| top_minus_bottom | 16 | 0.021532 | 0.021294 | 0.021426 | 0.020350 | 0.020230 | 0.020300 |
| center_minus_surround | 16 | 0.013117 | 0.013323 | 0.012499 | 0.011800 | 0.011940 | 0.012150 |
| left_minus_right | 32 | 0.024450 | 0.024650 | 0.025130 | 0.024780 | 0.023590 | 0.023220 |
| top_minus_bottom | 32 | 0.023722 | 0.023121 | 0.024128 | 0.023010 | 0.022010 | 0.021710 |
| center_minus_surround | 32 | 0.016552 | 0.016544 | 0.016488 | 0.015890 | 0.015750 | 0.015770 |
| left_minus_right | 64 | 0.023667 | 0.023651 | 0.024601 | 0.024340 | 0.021990 | 0.021461 |
| top_minus_bottom | 64 | 0.022908 | 0.021943 | 0.022876 | 0.022350 | 0.020410 | 0.019933 |
| center_minus_surround | 64 | 0.017840 | 0.017550 | 0.018267 | 0.017770 | 0.016840 | 0.016557 |
| left_minus_right | 128 | 0.020494 | 0.020201 | 0.021837 | 0.020900 | 0.018070 | 0.017693 |
| top_minus_bottom | 128 | 0.019664 | 0.018193 | 0.019821 | 0.018820 | 0.016400 | 0.016048 |
| center_minus_surround | 128 | 0.016506 | 0.016620 | 0.017076 | 0.016940 | 0.015180 | 0.014816 |

所有配对（包含每个方向/尺度的 CRPS）的差值及 95% CI 在
[p1_cross_model_signed_pairwise.csv](data/p1_cross_model_signed_pairwise.csv)。

## 3. 预测均值与不确定性贡献

完整表：
[p1_signed_mean_uncertainty.csv](data/p1_signed_mean_uncertainty.csv)
（120 行；8 个模型/条件 × 3 方向 × 5 尺度）。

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
  完整预算的 regional 训练；其独立评价仍在 job 1378。

## 6. 待 1378 完成后补齐

1. C-no-loading regional 独立 event metrics 与 signed projections；
2. C-no-loading regional vs A2 rho=0.5 的 signed composite 与 CRPS 比较；
3. Architecture interaction：

```text
(C_region - C_original) - (Noload_region - Noload_original)
```

并与上面的 **global sampling interaction** 分开报告；
4. 将 1378 对应的 target-valid 修正、审计和最终表格写回本文件及
   `P1_STATUS_20261219.md`。
