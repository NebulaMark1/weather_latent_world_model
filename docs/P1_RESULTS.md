# P1 初始结果：A2 Gaussian baseline

更新日期：2026-12-19。P0 扩展已停止；本文件记录 P1/P1.5 的首个新训练结果。
当前仅 A2 完成训练和评估；C/C-no-loading 训练仍在进行，不能做最终模型比较。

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

## 3. A2 在 P0.4 同一 128-window 子集上的结果

命令沿用 P0.4：MC=20、batch=2、seed=0、`--analytic-regional`。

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
  loss 已实现并通过单元测试；C/C-no-loading 的首轮训练正在 background 运行。
- MC=2、batch=4 的 C/C-no-loading 首轮训练在 31.4 GB GPU 上 OOM；已改为
  batch=2 重新提交。该 batch 差异是当前训练预算匹配的限制，需在结果中明确。
- batch=2 的 C baseline 在第一个 epoch 出现过一次 `grad=inf`（batch 250），
  随后恢复到有限值，未出现 loss=NaN；regional 任务目前没有该问题。该 spike
  需在训练完成后复查，并作为 P1.5 稳定性记录的一部分。
- 当前 C/C-no-loading 训练每 epoch 约 17 分钟量级，background 任务可能被抢占；
  首轮结果需要数小时量级才能齐备。
- P1.6：`--shared-noise-rho`、shared-noise 采样和解析
  `regional_shared_noise_variance` 已实现；128-window rho 网格任务已提交，
  尚无结果。
- B、C-no-loading、C + regional U-CRPS 的最终结果以及 P1.5 对照仍待训练完成。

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
- 两者目前差距不足以判断 regional loss 有效；需要 128-window regional
  评估。C 训练存在明显梯度尖峰和较高 val NLL 波动。
- C-no-loading original/regional 仍在运行：当前 best 分别约为 epoch 3
  （val NLL -2.6317）与 epoch 5（val NLL -2.58）；本轮尚未结束。
- C original/regional 的 128-window regional 评估已启动（job 1356）。

## 5. 结论与下一步

1. A2 基线已建立：确定性 latent + Gaussian decoder 提高了 pixel-level
   概率指标，但没有建立区域空间相关不确定性。
2. A2 区域 coverage 的恶化说明 P1.5 的 multi-scale regional supervision
   是必要的下一步，而不是可选增强。
3. 需要等 C 模型完成同数据训练后，再判断 A2/C 相对关系；当前不将旧 P0
   checkpoint 的对比作为最终结论。
4. 下一步：收集 C/C-no-loading 轮次，运行 A2 shared-noise rho 网格，
   然后按相同协议补充 B、finite-mixture 和 A2+regional Gaussian。
