# P2.0：Frozen backbone shared-noise evaluation

日期：2026-12-19 晚  
状态：完成。P1 的全部训练与评价记录保留；P2.0 未训练新模型、未修改
`lambda_region`、未扩大 global latent dimension。checkpoint 冻结。

后续有限相关长度 decoder noise 结果见
[P2_1_RESULTS.md](P2_1_RESULTS.md)；本文件保留 P2.0 原始协议与结果。

## 1. 协议

- 主 checkpoint：C-no-loading regional，best epoch 16；
- 冻结模型参数、latent transition、decoder mean、decoder logvar；
- calibration：P1 的 72 个 balanced calibration events，排除目标完全缺失的
  `S831524` 后使用 **71 events**；
- rho 网格：`[0, 0.001, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5]`；
- 主选择标准：r8/r32/r64 analytic regional CRPS 的等权平均；
- rho 选择只使用 calibration；没有使用 independent 结果重选；
- independent：P1 的 146 个事件，排除 4 个目标完全缺失事件后有效 **142
  events**；
- test split 未使用。P1 independent 已参与研究方向决策，因此 P2.0 作为
  development validation，最终需要保留未使用的 test split。

## 2. 实现

- 保留 C 的原始 latent MC sampling，`MC=20`；
- 对每条 latent rollout、每个 lead 的 decoder conditional Gaussian 引入
  空间共享标量：

```text
noise = sqrt(1-rho) * epsilon_local + sqrt(rho) * epsilon_shared
```

- 每个 ensemble member / lead 独立生成一个空间共享标量；
- decoder 噪声使用私有 RNG stream，latent 仍使用原 global RNG stream，
  从而不同 rho 的 latent samples 保持一致；
- 每个 Gaussian mixture component 独立计算投影方差：

```text
var = (1-rho) * sum_i(w_i^2 * sigma_i^2)
      + rho * (sum_i(w_i * sigma_i))^2
```

- mixture 的 latent variance 完整保留，不重复计算、不丢弃；
- 同时支持 regional mean 和三个 signed projection；
- rho=0 路径与 P1 stochastic evaluator 的随机采样/解析路径一致；
- 主要实现位置：
  - `sevir_hwlm/evaluation/shared_noise.py`
  - `sevir_hwlm/metrics/probabilistic.py`
  - `sevir_hwlm/metrics/projections.py`
  - `scripts/evaluate_shared_noise_rho_calibration.py`
  - `scripts/evaluate_event_metrics.py`
  - `scripts/evaluate_signed_projections.py`
  - `scripts/evaluate_probabilistic.py`

## 3. Calibration rho 选择

完整结果：[p2_shared_noise_rho_calibration.csv](data/p2_shared_noise_rho_calibration.csv)
和 [JSON](data/p2_shared_noise_rho_calibration.json)。

| rho | r8 analytic CRPS | r32 analytic CRPS | r64 analytic CRPS | 等权平均 |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.031174 | 0.023936 | 0.019490 | 0.024867 |
| 0.001 | 0.031115 | 0.023786 | 0.019279 | 0.024726 |
| 0.01 | 0.030650 | 0.022926 | 0.018306 | 0.023961 |
| 0.025 | 0.030054 | 0.022128 | 0.017554 | 0.023245 |
| 0.05 | 0.029335 | 0.021363 | 0.016930 | 0.022543 |
| 0.1 | 0.028406 | 0.020581 | 0.016415 | 0.021801 |
| **0.25** | **0.027127** | **0.019911** | **0.016300** | **0.021112** |
| 0.5 | 0.026558 | 0.020127 | 0.017050 | 0.021245 |

选择结果：**rho = 0.25**（等权平均最小；rho=0.5 接近但未选中）。
calibration 使用 71 个 target-valid events、MC=20，并用同一组 latent rollout
计算所有 rho 的解析统计以复用 forward。

## 4. Independent target comparison

比较对象：

- A2 original（P1 A2 independent）
- A2 shared rho=0.5
- A2 shared rho=0.25
- C+regional
- C-no-loading regional
- C-no-loading regional + shared rho=0.25

A2 original/shared、C+regional、C-no-loading regional 的 baseline 结果复用 P1
target-valid 文件；P2.0 只为 C-no-loading regional + shared rho=0.25 新增了
event metrics 与 signed projections 两次评价。calibration 中 8 个 rho 共用
同一次 latent forward。

完整模型汇总：
[p2_target_model_summary.csv](data/p2_target_model_summary.csv)；
全部 pairwise bootstrap（405 行、5000 次）：
[p2_target_pairwise_bootstrap.csv](data/p2_target_pairwise_bootstrap.csv)。
汇总文件同时记录 `n_events_total=146` 与 `n_events_target_valid=142`；
所有指标汇总和 bootstrap 使用 142 个 target-valid 事件。

### 4.1 主要指标（target-valid 142 events）

| model | MSE | MAE | mixture NLL | ensemble CRPS | r64 aCRPS | r64 cov90 | signed composite | signed MAE | G | root ratio r64 | root ratio r128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 original | 0.008225 | 0.045362 | -1.5053 | 0.035231 | 0.022109 | 0.0658 | 0.018465 | 0.020275 | 0.001810 | 0.0308 | 0.0164 |
| A2 shared rho=0.5 | 0.008225 | 0.045362 | -1.5053 | 0.035304 | 0.017963 | 0.9632 | 0.017334 | 0.020275 | 0.002941 | 1.0922 | 1.3169 |
| A2 shared rho=0.25 | 0.008225 | 0.045362 | -1.5053 | 0.035280 | 0.017178 | 0.9208 | 0.017493 | 0.020275 | 0.002783 | 0.7726 | 0.9312 |
| C+regional | 0.008722 | 0.048789 | -2.1322 | 0.039423 | 0.022733 | 0.2178 | 0.018830 | 0.021379 | 0.002549 | 0.1493 | 0.1545 |
| C-no-loading regional | 0.007809 | 0.042348 | -2.9178 | 0.033162 | 0.018621 | 0.2103 | 0.017034 | 0.019454 | 0.002420 | 0.1043 | 0.0775 |
| **C-no-loading regional + shared rho=0.25** | **0.007809** | **0.042348** | **-2.9178** | 0.033194 | **0.015535** | **0.9346** | **0.016387** | **0.019454** | **0.003067** | **0.8572** | **1.0375** |

`root ratio = sqrt(mean(predictive_variance) / mean(MSE))`。

### 4.2 C shared-noise 相对各对照的 pairwise delta

下表为 `target - C shared`；越低越好的指标正值表示 C shared 更好。
完整 405 行包括所有指标和所有模型对。

| target | signed composite delta | aCRPS r64 delta | coverage90 r64 delta | G delta |
| --- | ---: | ---: | ---: | ---: |
| A2 original | +0.002078 [0.001882, 0.002259] | +0.006575 [0.005429, 0.007946] | -0.8688 [-0.8830, -0.8526] | -0.001257 [-0.001360, -0.001160] |
| A2 shared rho=0.5 | +0.000948 [0.000765, 0.001113] | +0.002428 [0.001227, 0.003632] | +0.02866 [0.01978, 0.03749] | -0.000126 [-0.000188, -0.000073] |
| A2 shared rho=0.25 | +0.001106 [0.000924, 0.001272] | +0.001643 [0.000524, 0.002836] | -0.01383 [-0.02188, -0.00693] | -0.000285 [-0.000353, -0.000223] |
| C+regional | +0.002443 [0.002185, 0.002692] | +0.007199 [0.005421, 0.008901] | -0.7168 [-0.7337, -0.6991] | -0.000518 [-0.000616, -0.000432] |
| C-no-loading regional | +0.000647 [0.000602, 0.000695] | +0.003087 [0.002443, 0.003895] | -0.7243 [-0.7383, -0.7093] | -0.000647 [-0.000695, -0.000602] |

### 4.3 结论

1. C-no-loading regional + shared rho=0.25 的 signed composite 为 **0.016387**，
   低于 A2 rho=0.5（0.017334）、A2 rho=0.25（0.017493）、C+regional
   （0.018830）、C-no-loading regional（0.017034）和 A2 original（0.018465）。
2. 相对 C-no-loading regional baseline，shared noise 显著改善 analytic CRPS
   和 coverage，但 pixel MSE/MAE/mixture NLL 完全相同（符合 pixel marginal
   Gaussian 保持不变的预期）；ensemble CRPS 的差值 CI 跨 0。
3. 相对 A2 shared rho=0.5，C shared 的 pixel 和 signed composite 更低。
   coverage90 应以接近 0.9 为目标：C shared r64 coverage 为 0.9346，
   A2 rho=0.5 为 0.9632；C shared 更接近 0.9。root ratio 也是 C shared
   更接近 1（r128：1.0375 vs 1.3169），而不是 A2 rho=0.5 更接近 1。
4. C shared 的 `G = signed MAE - signed CRPS` 为 0.003067，高于所有对照；
   这表示相对确定性均值预测的概率分数收益更高，不能被解释为协方差的
   因果贡献。
5. 大尺度仍有过度离散迹象：C shared 的 r128 逐事件 spread-skill 均值较高，
   但 root-of-mean ratio 为 1.0375；A2 rho=0.5 的 r128 root ratio 为
   1.3169。因此不能用单一算术平均或 coverage 判断过离散。
6. 没有使用 independent 重新选 rho；选择固定为 0.25。P2.0 是 development
   validation，最终结论仍需未使用 test split。

## 5. P1 诊断：signed composite 的 G 分解

`G = signed_composite_MAE - signed_composite_CRPS`，其中 MAE/CRPS 均为
3 个非均值方向 × 5 个尺度的等权平均。完整结果在
[p1_signed_composite_g_decomposition.csv](data/p1_signed_composite_g_decomposition.csv)
和 `P1_FINAL_RESULTS.md` 第 7 节。

关键：

- C+regional vs C original：G delta +0.000131，95% CI [0.000109, 0.000154]；
- C-no-loading regional vs C-no-loading original：G delta +0.000041，
  CI [-0.000021, 0.000109]；
- C-no-loading regional vs A2 rho=0.5：G delta -0.000521，
  CI [-0.000582, -0.000459]；
- C-no-loading regional vs C+regional：G delta -0.000129，
  CI [-0.000189, -0.000062]。

G 是相对均值基线的概率分数增益，不直接等同于协方差学习的因果贡献。

## 6. 单元测试

新增 `tests/test_shared_noise.py`，覆盖：

- rho=0 与原有 stochastic/analytic evaluator 一致；
- 相同 latent rollout 下 pixel marginal Gaussian 方差不变；
- 私有 RNG 不改变 latent RNG 序列（各 rho 使用一致 latent samples）；
- mixture signed projection 解析方差与大样本 Monte Carlo 一致；
- 部分 mask、完全缺失 lead/region、近零区域方差的有限性。

当前测试结果：`97 passed`。

## 7. 暂缓事项

未训练新模型、未修改 `lambda_region`、未扩大 global latent dimension。
距离相关噪声、可学习相关结构等待 P2.0 固定 rho 结果后再决定。
