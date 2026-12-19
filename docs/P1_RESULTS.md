# P1 初始结果：A2 Gaussian baseline

更新日期：2026-12-19。P0 扩展已停止；本文件记录 P1/P1.5 的首个新训练结果。
当前 A2 完成；C original 与 C+regional 完成（旧 128-window 结果仍仅探索性）；
C-no-loading original 完成、C-no-loading + regional 训练也已完成。新的独立事件
评价协议见 `P1_DIAGNOSTICS.md`，不能用旧 128-window 结果做最终比较。
最新的独立评价结果与当前未完成项见 `P1_STATUS_20261219.md`；其中
C-no-loading regional 的独立评估（job 1378）已完成。完整的交互、跨模型、
均值/不确定性和 spread-skill 分析见 `P1_FINAL_RESULTS.md`。
P2.0 frozen-backbone shared-noise 结果见 `P2_0_RESULTS.md`。

## 1. A2 训练

- 数据：`dev_scale1254`；初始化：`outputs/stage-a-scale1254-v1/best.pt`。
- 模型：deterministic prior/posterior/transition + Gaussian decoder；
  无 latent sampling、无 KL。
- 训练：batch=4、LR=1e-4、20 epochs、validation 256 windows、按 validation
  Gaussian NLL 选择模型。
- 结果：第 18 epoch early stop；best epoch=12。

| 指标 | A2 best epoch 12 |
| --- | ---: |
| val_forecast_nll | -2.7879 |
| val_forecast_mse | 0.007138 |
| val_forecast_mae | 0.04152 |
| val_forecast_crps | 0.03075 |

最后 epoch 18 的 val_mse 更低（0.00662），但 val_nll 更差
（-2.7023）；按预注册的 validation NLL 协议仍使用 best epoch 12。

## 2. A2 完整 1,293-window val

`scripts/evaluate.py`，A2 best，`--max-windows 1293`：

| 指标 | A2 | Stage A 1254（同 val） |
| --- | ---: | ---: |
| MSE | 468.27 | 450.47 |
| MAE | 10.669 | 9.086 |
| CSI16 | 0.7313 | 0.7688 |
| Gaussian NLL | -2.0322 | — |
| Gaussian CRPS | 0.03152 | — |

A2 的中心点指标比 Stage A 差；这不是“Gaussian decoder 自动改善预测”的证据。
A2 增加了逐像素条件不确定性，但没有 global/local latent 空间相关结构。

## 3. A2 在 P0.4 同一 128-window 子集上的结果（探索性）

命令沿用 P0.4：MC=20、batch=2、seed=0、`--analytic-regional`。
该 128-window 子集与 256-window checkpoint selection 子集重叠
（旧 128 的 114 个 event 全部落入 selection events），因此只用于与历史记录
对照，不作为最终评价。

| model | MSE | MAE | mixture NLL | ensemble CRPS | r=64 analytic cov90 | r=64 spread-skill | r=64 interval width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | 448.82 | 10.314 | -2.9581 | 0.03178 | 0.0689 | 0.0363 | 0.00308 |
| C (旧 checkpoint) | 507.40 | 11.123 | -2.3741 | 0.03593 | 0.2061 | 0.0748 | 0.00815 |
| C-no-loading | 527.65 | 11.181 | -2.3464 | 0.03638 | 0.1648 | 0.0530 | 0.00614 |
| B | 686.17 | 13.313 | -2.2054 | 0.04281 | 0.0699 | 0.0353 | 0.00581 |

关键观察：

- A2 在 128-window 子集上的 pixel MSE、NLL、CRPS 优于旧 C/B；
  但这不能当作最终模型优越性证据：训练初始化、checkpoint 和数据预算不同。
- A2 的 r=64 analytic coverage 只有 0.069，spread-skill 0.036，说明 decoder
  Gaussian 的不确定性仍然是逐像素的、缺乏空间相关结构；即使 pixel NLL 较好，
  区域概率校准仍然很差。
- A2 的 `latent_fraction` 为 0；所有预测方差都来自 decoder。与 C 的
  latent/decoder 分解对照，可用于后续 P1.5 检验。
- A2 的 normalized Variogram all 为 0.02555（C 旧 checkpoint 0.03075），
  但区域 coverage 仍严重不足；不能只用 Variogram 判断概率校准。

## 4. P1.5 / P1.6 当前状态

- P1.5：U-statistic Gaussian-mixture CRPS、MC trainer 和 multi-scale regional
  loss 已实现并通过单元测试。
- MC=2、batch=4 的 C/C-no-loading 首轮训练在 31.4 GB GPU 上 OOM；已改为
  batch=2 重新提交。该 batch 差异是当前训练预算匹配的限制，需在结果中明确。
- C original / C+regional 都 early stop 于 epoch 8，best epoch=2；C-no-loading
  original 完成于 epoch 9，best epoch=3；C-no-loading+regional 仍在运行
  （best epoch 9 左右，val NLL 约 -2.75）。
- P1.6：`--shared-noise-rho`、shared-noise 采样和解析
  `regional_shared_noise_variance` 已实现；修正后的 128-window rho 网格已完成
  （见 4.1）；旧 fixed-last-window calibration 上按平均 analytic CRPS
  会选到 rho=0.5，但与 0.25 接近并列。该旧结果只作固定末窗口对照；
  修正后的 balanced one-per-event calibration 也选择 rho=0.5；独立事件
  主评价、event metrics、signed projections 和 0.25 敏感性对照正在排队。
- B、finite-mixture、A2+regional 以及 P1.5 的独立评价尚未完成。

### 4.1 P1.6 shared-noise 修正结果（A2，128 windows）

第一版 shared-noise 采样把 g 处理成了“同一批内所有成员共享、且逐像素
独立”的噪声，不符合区域方差公式；已改为“每个 member、每个 lead 一个标量
g，跨空间共享”，并重跑。下面的结果是修正后的。

r=64 full-region：

| rho | coverage 90% | regional CRPS | regional sample variance |
| ---: | ---: | ---: | ---: |
| 0 | 0.0588 | 0.01898 | 1.76e-6 |
| 0.01 | 0.3057 | 0.01707 | 4.89e-5 |
| 0.05 | 0.5868 | 0.01549 | 2.38e-4 |
| 0.10 | 0.7281 | 0.01501 | 4.74e-4 |
| 0.25 | 0.8784 | 0.01516 | 1.18e-3 |
| 0.50 | 0.9432 | 0.01635 | 2.36e-3 |

- pixel MSE 完全不变（448.82）；pixel ensemble CRPS 从 0.03178 到 0.03181
  基本不变；
- 区域 coverage 从严重不足变为接近 nominal（rho=0.25 时 0.878）；
  区域 CRPS 在 rho=0.10–0.25 最好；
- 同一批 rho 下，像素指标基本不变但区域指标显著改善，说明缺少的主要是
  空间共享相关性，而不是逐像素方差；
- 注意：JSON 中的 regional `spread_skill_ratio` 仍由 component variance 计算，
  shared-noise 下应改用 `sample_variance` 派生；该指标尚未单独改口径。

### 4.2 C 训练早期状态

- C original：epoch 2 best（val NLL -2.4012），epoch 8 early stop；
- C + regional U-CRPS：epoch 2 best（val NLL -2.3552），epoch 8 early stop；
  train region loss 约 0.06–0.07；
- C 训练存在明显梯度尖峰、较高 val NLL 波动和 AMP scaler backoff；
  具体见 `P1_DIAGNOSTICS.md`。
- C-no-loading original 已完成：epoch 3 best（val NLL -2.6317），epoch 9
  early stop。
- C-no-loading + regional 已完成：best epoch 16（val NLL -2.8451），最终
  epoch 20（val NLL -2.8010）；独立 event/signed 评估（job 1378）已完成。

### 4.3 C original / C+regional 的旧 128-window 探索性结果

同一旧 128-window、MC=20：

| model | MSE | mixture NLL | ensemble CRPS | r=64 coverage | r=64 analytic coverage | r=64 analytic CRPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C original | 497.54 | -2.4663 | 0.03653 | 0.1123 | 0.1255 | 0.02353 |
| C + regional | 475.78 | -2.4467 | 0.03631 | 0.1942 | 0.2187 | 0.01961 |

C+regional 在该探索性子集上改善了 MSE、r=64 coverage 和区域 CRPS，但 mixture
NLL 略差；这不能替代独立事件评价，且 lambda_region 的梯度贡献可能偏小
（见 `P1_DIAGNOSTICS.md`）。

## 5. 结论与下一步

1. A2 基线已建立：确定性 latent + Gaussian decoder 提高了 pixel-level
   概率指标，但没有建立区域空间相关不确定性。
2. A2 区域 coverage 的恶化说明 P1.5 的 multi-scale regional supervision
   是必要的下一步，而不是可选增强。
3. 独立事件结果中，C+regional 相对 C original 显著改善 MSE、区域 analytic
   CRPS 和 coverage，但 NLL、ensemble CRPS 和 signed composite 的置信区间
   仍跨 0。
4. A2 shared-noise rho=0.5 显著改善区域 coverage 与 analytic CRPS；
   但大尺度 spread-skill >1，存在过离散迹象。rho 固定为 0.5 主对照、
   0.25 敏感性对照。
5. C-no-loading original 相对 C original 的 CRPS 更好但 coverage 更差；
   global_mean_only 在两个 C 模型上都显著恶化 NLL、区域 CRPS 和 coverage。
6. 16-event 梯度审计显示 Trainer regional loss 的梯度量级约 0.10–0.26，
   不支持把 lambda_region 提高一个数量级；当前未调整 lambda。
7. 1378 已完成；C-no-loading regional 的统一 target-valid 修正、四组
   architecture/sampling interaction bootstrap 和最终文档见
   `P1_FINAL_RESULTS.md`。B/finite-mixture/大规模超参训练继续暂缓。
