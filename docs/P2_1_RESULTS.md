# P2.1 — Frozen backbone spatially correlated decoder noise

日期：2026-12-19  
状态：calibration 已完成；independent evaluation 正在运行。以下是当前已确定的
协议、实现、性能测试和 calibration 结果。最终 independent 与诊断结果完成后
会在本文件补齐。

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
20 global rhos、scales 8/32/64、52 个候选配置）：

- elapsed：**4.48 s**
- peak CUDA memory：**1.68 GB**

完整 calibration（71 个 target-valid events，同样 52 个配置）：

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

因此 calibration 中存在稳定但幅度较小的有限长度优势；仍需 independent
event-level 验证。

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

正在运行：

- A2 shared rho=0.5 与 rho=0.25；
- C-no-loading regional baseline；
- C-no-loading regional + global rho=0.25；
- C-no-loading regional + calibration-optimal global rho=0.3；
- C-no-loading regional + calibration-optimal finite length=16, rho=0.5。

将按 P2.1 要求统一报告 pixel metrics、5-scale regional CRPS、coverage
50/80/90/95、pooled spread-skill、signed projection 完整指标、signed
composite/MAE/G，并做 5000 次 paired event bootstrap。

## 7. 补充诊断

已确定历史强度分组定义（calibration 中位数阈值，基于最后可观测输入帧的
有效 VIL 均值）：`0.0764478`。见
[p21_intensity_threshold.json](data/p21_intensity_threshold.json)。

lead groups、intensity groups 和方差分解的诊断仍在实现/运行中。

## 8. 暂缓事项

未训练新模型、未修改 `lambda_region`、未扩大 global latent dimension。
输入依赖可学习相关结构待 P2.1 独立结果后再讨论。

## 9. 测试

新增有限相关长度测试，覆盖：

- zero-padding 卷积的逐像素方差归一化；
- 最终相关核尺度与 `kernel_std = length/sqrt(2)` 的关系；
- block covariance projection variance 对大样本 Monte Carlo；
- 与现有 global-shared/independent projection variance 的兼容性；
- partial mask、完全缺失 lead 的有限性。

当前完整测试：**101 passed**。
