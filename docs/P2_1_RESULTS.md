# P2.1 — Frozen backbone spatially correlated decoder noise

日期：2026-12-20  
状态：P2.1 完成；calibration、independent evaluation 与补充诊断均已完成。

## 1. 固定条件

- checkpoint：C-no-loading regional，best epoch 16；
- 冻结全部模型参数；
- 不重新训练 backbone；
- 不修改 `lambda_region`；
- 不修改 latent transition、decoder mean、decoder logvar；
- 保留 MC=20 和原始 latent sampling；
- 不同 noise configuration 使用相同 latent rollout；
- calibration / independent development validation 沿用 P2.0；
- test split 未使用。

## 2. 空间相关 Gaussian field

对 correlation length ℓ，定义最终随机场相关核的标准差为 ℓ；因此 Gaussian
convolution kernel 的标准差是

```text
sigma_kernel = ℓ / sqrt(2)
```

使用可分离一维 Gaussian 卷积、zero padding，并对每个输出位置用
`D_i = sum_j A_ij^2` 的平方根归一化：

```text
G = D^{-1/2} A xi
Y = mu + sigma * (sqrt(1-rho) epsilon + sqrt(rho) G)
```

这样边界与内部的每个像素边缘方差均为 1。实现不显式构造 H*W 的完整二维
协方差矩阵；二维协方差写成 `C_y ⊗ C_x`，regional 和 signed projection 的
解析方差通过 1D block covariance 计算。

解析投影方差：

```text
v = w * sigma
V_w = (1-rho) ||v||^2 + rho ||B^T v||^2
B = D^{-1/2} A
```

每个 Gaussian mixture component 独立计算；保留 latent rollout 之间的
mixture variance。regional mean、left-right、top-bottom、center-surround、
部分 target mask 和完全缺失 region 均使用同一权重/方差路径。

## 3. 小批量性能测试

一窗 benchmark（1 个 calibration window、MC=20、6 lengths、5 finite rhos、
20 global rhos、scales 8/32/64、51 个候选配置）：

- elapsed：**4.48 s**
- peak CUDA memory：**1.68 GB**

完整 calibration（71 个 target-valid events，同样 51 个配置）：

- elapsed：**118.08 s**
- peak CUDA memory：**1.69 GB**

所有 rho/length 共用每个 window 的一次 latent forward；不同 rho 的投影方差
由 V0/V1 线性组合得到。

## 4. Calibration selection

候选：

- finite：`rho ∈ {0.1,0.25,0.5,0.75,1.0}`，`length ∈ {4,8,16,32,64,128}`；
- global shared：同一 rho 网格及更细的 0.05 步长网格；
- independent：rho=0 对照。

选择标准：

```text
S = (CRPS_8 + CRPS_32 + CRPS_64) / 3
```

在 71 个 target-valid calibration events 上按事件平均，再做 5000 次
calibration event bootstrap。

| family | selected | r8 CRPS | r32 CRPS | r64 CRPS | S |
| --- | --- | ---: | ---: | ---: | ---: |
| independent | rho=0 | 0.031364 | 0.024201 | 0.019803 | 0.025122 |
| global shared control | rho=0.25 | 0.027296 | 0.020131 | 0.016551 | 0.021326 |
| global shared | rho=0.3 | 0.027090 | 0.020104 | 0.016655 | 0.021283 |
| finite | length=16, rho=0.5 | 0.026743 | 0.020113 | 0.016553 | **0.021136** |

各空间尺度的单独最优：

| scale | best finite | CRPS | best global shared | CRPS |
| ---: | --- | ---: | --- | ---: |
| 8 | length=4, rho=1.0 | 0.026710 | rho=0.6 | 0.026709 |
| 32 | length=16, rho=0.5 | 0.020113 | rho=0.3 | 0.020104 |
| 64 | length=64, rho=0.25 | 0.016508 | rho=0.2 | 0.016494 |

Bootstrap 下：

- finite 最优配置 72.1% 选到 length=16, rho=0.5；
- finite 次优 length=16, rho=0.75 为 27.0%；
- global 最优配置 44.1% 选到 rho=0.3，31.7% 选到 rho=0.35；
- finite 最优相对 global 最优 rho=0.3 的 calibration S 差值
  **-0.0001466**，95% CI [-0.0002087, -0.0000727]；
- finite 最优相对 P2.0 global rho=0.25 的 S 差值 **-0.0001895**，
  95% CI [-0.0002295, -0.0001508]。

完整候选表中，前几名依次为：

1. finite length=16, rho=0.5：0.021136
2. finite length=16, rho=0.75：0.021179
3. finite length=32, rho=0.5：0.021209
4. finite length=8, rho=1.0：0.021275
5. global rho=0.3：0.021283

因此 calibration 中存在稳定但幅度较小的有限长度优势；independent
event-level 验证见第 6 节。

完整候选：
[p21_calibration_candidates.csv](data/p21_calibration_candidates.csv)；
选择与稳定性：
[p21_calibration_selection.json](data/p21_calibration_selection.json)。

## 5. P2.0 文档修正

按 P2.1 要求已修正：

- P2.0 model summary 与 pairwise bootstrap 现在区分
  `n_events_total=146` 和 `n_events_target_valid=142`；所有指标汇总使用 142
  个 target-valid 事件；
- C shared r128 root-of-mean ratio 为 1.0375，A2 shared rho=0.5 为 1.3169；
  C shared 更接近 1（此前文字方向写反）；
- coverage90 以接近 0.9 为目标，不把数值更高视为更好；C shared r64 为
  0.9346，A2 shared rho=0.5 为 0.9632，C shared 更接近 0.9。

P2.0 原始结果继续保留；上述只是文档/汇总字段修正。

## 6. Independent evaluation

已完成：

- A2 shared rho=0.5 与 rho=0.25；
- C-no-loading regional baseline；
- C-no-loading regional + global rho=0.25；
- C-no-loading regional + calibration-optimal global rho=0.3；
- C-no-loading regional + calibration-optimal finite length=16, rho=0.5。

所有模型在 142 个 target-valid independent events 上评估；所有 pairwise
比较使用 5000 次 paired event bootstrap。

### 6.1 Regional CRPS 与 target comparison

独立 target-valid 142 events 上的 regional CRPS composite：

| model | r8 CRPS | r32 CRPS | r64 CRPS | S |
| --- | ---: | ---: | ---: | ---: |
| A2 shared rho=0.5 | 0.029858 | 0.021935 | 0.017963 | 0.023252 |
| A2 shared rho=0.25 | 0.030773 | 0.021874 | 0.017178 | 0.023275 |
| C-no-loading regional | 0.032731 | 0.024081 | 0.018621 | 0.025144 |
| C-no-loading regional + global rho=0.25 | 0.028273 | 0.019819 | 0.015535 | 0.021209 |
| C-no-loading regional + global rho=0.3 | 0.028044 | 0.019809 | 0.015690 | 0.021181 |
| **C-no-loading regional + finite length=16 rho=0.5** | 0.027655 | 0.019818 | 0.015425 | **0.020966** |

Event-level paired bootstrap（142 events）：

- finite optimum - global rho=0.3 的 S：**-0.0002149**，
  95% CI [-0.0002624, -0.0001614]；
- finite optimum - global rho=0.25 的 S：**-0.0002432**，
  95% CI [-0.0002747, -0.0002124]；
- finite optimum - A2 shared rho=0.5：**-0.0022858**，
  95% CI [-0.0034234, -0.0011410]；
- finite optimum - A2 shared rho=0.25：**-0.0023091**，
  95% CI [-0.0034489, -0.0012261]；
- finite optimum - C-no-loading regional：**-0.0041782**，
  95% CI [-0.0048914, -0.0035981]；
- 分尺度 finite - global rho=0.3：
  - r8：-0.0003893，95% CI [-0.0005150, -0.0002771]；
  - r32：+0.0000094，95% CI [0.0000044, 0.0000150]（finite 略差）；
  - r64：-0.0002649，95% CI [-0.0004810, +0.0000029]（跨 0）。

Coverage90 跨尺度（event metrics）：

| model | r8 | r16 | r32 | r64 | r128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| global rho=0.3 | 0.855 | 0.880 | 0.913 | 0.945 | 0.965 |
| finite length=16 rho=0.5 | 0.900 | 0.912 | 0.912 | 0.887 | 0.849 |

finite kernel 使小尺度覆盖更接近 0.9，同时把大尺度的高覆盖拉低；但 r64/r128
落到 0.9 以下，因此不是“所有尺度同时更好”，而是把覆盖误差从大尺度过覆盖
转移为较小尺度的改善和大尺度欠覆盖。

### 6.2 Signed composite 与完整 signed 指标

独立 signed composite（142 target-valid events）：

| model | signed composite CRPS | signed MAE | G |
| --- | ---: | ---: | ---: |
| A2 shared rho=0.5 | 0.017334 | 0.020275 | 0.002941 |
| A2 shared rho=0.25 | 0.017493 | 0.020275 | 0.002783 |
| C-no-loading regional | 0.017034 | 0.019454 | 0.002420 |
| C-no-loading regional + global rho=0.25 | 0.016387 | 0.019454 | 0.003067 |
| C-no-loading regional + global rho=0.3 | 0.016353 | 0.019454 | 0.003101 |
| **C-no-loading regional + finite length=16 rho=0.5** | **0.014907** | 0.019454 | **0.004547** |

finite - global rho=0.3 的 signed composite 差值 **-0.0014466**，5000 次
paired event bootstrap 95% CI [-0.0016319, -0.0012749]；相对 P2.0 global
rho=0.25 的差值 **-0.0014800**，95% CI [-0.0016688, -0.0013042]；相对
A2 shared rho=0.5 / rho=0.25 的差值分别为 **-0.0024275** /
**-0.0025861**，95% CI 分别为 [-0.0026905, -0.0021631] /
[-0.0028574, -0.0023132]。

signed MAE 在 C 系列模型间相同，finite 的 G 更高来自 analytical CRPS
下降；G 是相对确定性均值预测的概率分数收益，不是协方差学习的因果贡献。
3 个 signed directions × 5 scales 的 CRPS、NLL、MAE、MSE、predictive
variance、coverage50/80/90/95、interval width 与 spread-skill 见
[p21_signed_full_metrics.csv](data/p21_signed_full_metrics.csv)。

### 6.3 Coverage 与 pixel metrics

各 target model 在 r64 的 coverage：

| model | cov50 | cov80 | cov90 | cov95 |
| --- | ---: | ---: | ---: | ---: |
| A2 shared rho=0.5 | 0.758 | 0.936 | 0.963 | 0.975 |
| A2 shared rho=0.25 | 0.615 | 0.867 | 0.921 | 0.946 |
| C-no-loading regional | 0.088 | 0.166 | 0.210 | 0.245 |
| C-no-loading regional + global rho=0.25 | 0.736 | 0.897 | 0.935 | 0.954 |
| C-no-loading regional + global rho=0.3 | 0.762 | 0.911 | 0.945 | 0.961 |
| **C-no-loading regional + finite length=16 rho=0.5** | 0.638 | 0.832 | 0.887 | 0.917 |

所有 5 个 scale 的 coverage50/80/90/95、root spread-skill ratio、pixel
MSE/MAE/mixture NLL/ensemble CRPS 见
[p21_target_model_summary.csv](data/p21_target_model_summary.csv)；
成对 bootstrap 见
[p21_target_pairwise_bootstrap.csv](data/p21_target_pairwise_bootstrap.csv)。

C 系列模型的 pixel MSE、MAE、mixture NLL 完全相同（噪声配置不改变
component mean/logvar）：MSE=0.0078089、MAE=0.0423481、mixture
NLL=-2.91776；A2 相同项为 0.0082251、0.0453624、-1.50534。
ensemble CRPS 为 C baseline 0.0331622、global rho=0.3 0.0331976、
finite 0.0331366（finite 略低）。

### 6.4 推理耗时与显存

基于本次独立评估的 wall-time：

- C regional event metrics：约 12-13 min / 146 windows（MC=20、4 个
  coverage levels），约 5.3 s/window；
- C signed projections：约 43-45 min / 146 windows，约 18 s/window；
- A2 signed projections：约 37 min / 146 windows；
- 校准和 target evaluation 的峰值 CUDA 显存约 1.69 GB。

这些是整作业 wall-time，包含数据加载、MC rollout 和 coverage quantile；
不是纯 forward latency。

## 7. 补充诊断

历史强度分组定义：calibration 最后可观测输入帧（frame 13）有效 VIL 均值
的中位数阈值 `0.0764478`；independent 中 high/low 分别为 79/63 events。
见 [p21_intensity_threshold.json](data/p21_intensity_threshold.json)。

### 7.1 Lead groups

finite - global rho=0.3 的 regional analytic CRPS 差值（负值表示 finite
更好）：

| scale | lead 1-4 | lead 5-8 | lead 9-12 |
| ---: | ---: | ---: | ---: |
| 8 | -0.0000342 | -0.0004171 | -0.0006519 |
| 16 | +0.0001715 | -0.0001500 | -0.0003688 |
| 32 | +0.0000129 | +0.0000006 | +0.0000059 |
| 64 | -0.0006984 | -0.0003999 | +0.0000968 |
| 128 | -0.0015050 | -0.0012967 | -0.0005438 |

finite 的收益随 scale/lead 变化；没有在所有 lead 上一致正收益。r8/r128
全 lead 改善，r64 后段 lead 略差，r32 基本持平略差。

### 7.2 Intensity groups

相同的差值（finite - global rho=0.3）：

| scale | high intensity | low intensity |
| ---: | ---: | ---: |
| 8 | -0.0004881 | -0.0002661 |
| 16 | -0.0001486 | -0.0001183 |
| 32 | +0.0000039 | +0.0000162 |
| 64 | -0.0005423 | +0.0000902 |
| 128 | -0.0017266 | +0.0000056 |

finite 在 high-intensity 事件上收益更明显（r8/r16/r64/r128），low-intensity
的变化接近 0 或略差；这不是“所有强度组都改善”。

### 7.3 Variance decomposition

每个 scale/lead/region 上，latent mean variance 为 component 之间的方差；
decoder independent/correlated variance 分别为 `(1-rho) V0` 与
`rho V1`；总预测方差为三项之和（逐项求和，诊断实现中直接验证）。

| scale | config | latent | decoder independent | decoder correlated | total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | global rho=0.3 | 1.904e-5 | 1.805e-6 | 1.719e-3 | 1.740e-3 |
| 64 | finite l16 rho=0.5 | 1.904e-5 | 1.289e-6 | 7.806e-4 | 8.009e-4 |
| 128 | global rho=0.3 | 6.748e-6 | 2.860e-7 | 1.542e-3 | 1.549e-3 |
| 128 | finite l16 rho=0.5 | 6.748e-6 | 2.043e-7 | 2.452e-4 | 2.522e-4 |

latent mean variance 在相同 scale 上不随 noise 配置变化；finite 在大尺度
显著降低 decoder correlated variance，从而降低总预测方差（这解释了
r64/r128 的 coverage 下降），同时小尺度增加方差（r8/r16 coverage 更接近
0.9）。整体方差结构不是被简单缩小，而是随 scale 改变。

完整诊断表：[p21_diagnostics.csv](data/p21_diagnostics.csv)。

## 8. 结论与限制

- 独立 142 events 上，finite l16 rho=0.5 的 S=0.020966，低于 global
  rho=0.3（0.021181）、global rho=0.25（0.021209）及所有 A2/baseline；
  5000 次 paired event bootstrap 的 95% CI 均不含 0；
- signed composite CRPS=0.014907，低于 global rho=0.3（0.016353）和
  global rho=0.25（0.016387），95% CI 均不含 0；
- pixel MSE/MAE/mixture NLL 不变，ensemble CRPS finite 略低；
- calibration 中 l16 是稳定但非唯一的最优长度（72.1%）；per-scale 最优
  length 分别为 4/16/64，说明空间尺度依赖；
- coverage 并非“全部同时缓解”：小尺度 r8/r16 更接近 0.9，r64/r128
  从 overcoverage 转为 undercoverage；
- calibration 候选表记录了 S、predictive variance 和 bootstrap 稳定性；
  5-scale coverage 与 signed 完整指标是在 independent 的 selected/control
  models 上记录的，没有对每个 calibration candidate 重复计算 signed/coverage；
- 以上结论仍是 development validation；test split 未使用，最终结论需要
  未使用的 test split；
- 未训练新模型、未修改 `lambda_region`、未扩大 global latent dimension。
  输入依赖可学习相关结构未在 P2.1 中尝试。

## 9. 测试

新增有限相关长度测试，覆盖：

- zero-padding 卷积的逐像素方差归一化；
- 最终相关核尺度与 `kernel_std = length/sqrt(2)` 的关系；
- block covariance projection variance 对大样本 Monte Carlo；
- 与现有 global-shared/independent projection variance 的兼容性；
- partial mask、完全缺失 lead 的有限性。

当前完整测试：**101 passed**。

## 10. P2.2 审计修正

- 本文件原先写的“52 个候选配置”应为 **51**（1 independent + 20 global +
  30 finite）；已修正。
- 原先 r64 finite - global rho=0.3 的手工 bootstrap CI 与
  `p21_target_pairwise_bootstrap.csv` 不一致；现在统一采用 pairwise CSV
  的 seed=0、142 events 结果，finite - global 为
  **-0.0002649**，95% CI **[-0.0004810, +0.0000029]**，跨 0。
- P2.0 global rho=0.25 与 P2.1 global rho=0.25 的差异审计、以及与 signed
  evaluator mean projection 的采样差异说明，记录在 P2.2 报告中。
