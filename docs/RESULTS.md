# 实验结果摘要（2026-12-18）

本文件汇总当前已经完成的可复核结果。所有训练/评估均在真实 SEVIR 数据上完成；
未完成的正式实验在末尾列出。中间产物位于 `outputs/`，详细过程记录见
`docs/VALIDATION.md`、`docs/ABLATIONS.md`、`docs/M3_PLAN.md` 和 `docs/M4_PLAN.md`。
讨论后的后续研究方向见 [NEXT_STAGE_PLAN.md](NEXT_STAGE_PLAN.md)。
上游 P0–P5 诊断计划和 P0 结果见 [P0_P5_PLAN.md](P0_P5_PLAN.md) 与
[P0_RESULTS.md](P0_RESULTS.md)。
P0.4 analytic regional probability / spatial-dependence 结果见
[P0_4_RESULTS.md](P0_4_RESULTS.md)。

## 1. 当前数据

- 2018 Jan-Apr random train block：537 events / 1,611 windows；
- 2018 Jan-Jun storm train block：追加后当前可用 train 为 **1,254 events / 3,762 windows**；
- 2019 Jan-Jun storm block：
  - val 431 events / 1,293 windows；
  - test 181 events / 543 windows；
- 已构建两个 manifest：
  - `dev_official_pilot`：train 537 / val 431 / test 181；
  - `dev_scale1254`：train 1,254 / val 431 / test 181；
- 规划中的完整 train split 是 19,038 windows；当前仍有多个 2018 block 和完整
  test block 在下载。
- 当前测试总数：**86 个 pytest 全部通过**。

## 2. staged Stage A/B/C pilots（2019 val，非正式全量）

三个 pilot 都使用 2019 Jan-Jun val、seed 0、20 epochs、256-window validation
subset、early stopping 6；Stage B 从 Stage A 初始化，Stage C 从 Stage B 初始化。
因为初始化方式和目标函数不同，这不是受控的 A/B/C 优劣比较。

| 模型 | best epoch | NLL | enc. MSE | MAE | CSI16 | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A deterministic | 19 | — | 507.09 | 9.808 | 0.7472 | 0.8300 | 0.8822 | 0.9409 |
| Stage B local Gaussian | 4 | -2.0184 | 706.75 | 13.693 | 0.7002 | 0.8788 | 0.7750 | 1.1340 |
| Stage C hierarchical (K=8) | 1 | -2.1037 | 535.56 | 11.578 | 0.7069 | 0.8943 | 0.7714 | 1.1594 |

- Stage B 在 epoch 10 early stop；val NLL 从 epoch 4 的 -2.1167 退化到
  epoch 10 的 +0.6625。
- Stage C 在 epoch 7 early stop；val NLL 从 epoch 1 的 -2.2335 退化到
  epoch 7 的 +1.2842。
- Stage B/C 都没有超过 Stage A 的 deterministic 指标；当前 staged 数据只有
  537 train events，B/C 存在明显过拟合/验证退化。
- `training.val_mc_samples` 的 MC validation 已在后续修改中实现（多条
  stochastic rollout、mixture mean/NLL、ensemble CRPS、固定 validation seed
  并恢复训练 RNG）；上述 B/C checkpoint 是在修复前按单样本 validation 训练并
  early-stop 的，不能代表新验证协议下的训练结果。
- 1,254-event scale-up Stage A（debug job 1304）已完成 20 epochs：best epoch 15，
  trainer 256-window val_total=0.042037、val MSE=0.006862、val MAE=0.035175；
  537-event Stage A 对应值为 0.045005/0.007536/0.037469（MSE 相对下降约 8.9%）。
  完整 1293-window val 复算为 MSE=450.47、MAE=9.086、CSI16=0.7688；537-event
  official pilot 为 507.09/9.808/0.7472。这支持“增加训练数据会改善确定性
  基线”（full-val MSE 相对下降约 11.2%），但不是对 Global Mist 的验证。

## 3. 内部 2018-val Stage A (非正式)

内部 split 为 430 train / 107 val events（1,290 / 321 windows）。Stage A 完成
20 epochs，best epoch 20；全 321 个内部 val windows 上：

- encoded MSE=244.41、MAE=7.239、CSI16=0.7539、POD=0.8552、SUCR=0.8642、
  BIAS=0.9896。

该 split 是 2018 内部时间切分，不是正式 2019 val。

## 4. staged 消融

均在正式 staged manifest（train 537 / val 431 events）上，使用 20 epochs、
256-window validation、seed 0：

| 消融 | NLL | enc. MSE | MAE | CSI16 | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A（multimodal，含 recon） | — | 507.09 | 9.808 | 0.7472 | 0.8300 | 0.8822 | 0.9409 |
| VIL-only deterministic | — | 505.03 | 9.883 | 0.7470 | 0.8334 | 0.8782 | 0.9490 |
| No reconstruction | — | 513.20 | 9.866 | 0.7458 | 0.8287 | 0.8818 | 0.9398 |
| Stage C hierarchical（loading） | -2.1037 | 535.56 | 11.578 | 0.7069 | 0.8943 | 0.7714 | 1.1594 |
| No global loading | -2.0905 | 553.76 | 11.608 | 0.7130 | 0.8793 | 0.7903 | 1.1127 |

- VIL-only 与三模态几乎持平：当前 staged 数据上 IR 输入没有可辨识增益；
- 关闭历史 reconstruction 后指标略差：辅助 reconstruction 有小幅帮助；
- no-loading 与 Stage C 结果混合（NLL/MSE 略差，部分 threshold 指标略好），
  两者 global KL 都约 0.005，global 分支均未充分训练，暂时不能判断 loading 的作用。

## 5. 缺失模态（内部 Stage A，321 val windows）

| 缺失模态 | enc. MSE | MAE | CSI16 | POD | SUCR |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 244.41 | 7.239 | 0.7539 | 0.8552 | 0.8642 |
| VIL | 1293.48 | 20.259 | 0.2837 | 0.3948 | 0.5022 |
| IR069 | 249.07 | 7.295 | 0.7526 | 0.8504 | 0.8674 |
| IR107 | 250.23 | 7.392 | 0.7488 | 0.8561 | 0.8566 |

VIL input 缺失明显退化；IR input 缺失影响较小，方向与 VIL-only 消融一致。

## 6. 概率评估（官方 staged val，MC=20，p=1 Energy Score）

同一验证子集、MC=20、seed=0 的 128-window 公平评估：

| 指标 | Stage B local | Stage C hierarchical | C-no-loading |
| --- | ---: | ---: | ---: |
| mixture NLL | -2.2054 | -2.3741 | -2.3464 |
| CRPS ensemble | 0.04281 | 0.03593 | 0.03638 |
| Energy Score（p=1） | 27.448 | 23.291 | 23.724 |
| Variogram | 20.914 | 19.148 | 18.857 |
| encoded MSE | 686.17 | 507.40 | 527.65 |
| coverage 0.5 / 0.9 | 0.6509 / 0.8718 | 0.6937 / 0.9070 | 0.6975 / 0.9003 |
| latent-induced variance | 2.01e-5 | 3.57e-5 | 2.82e-5 |
| decoder conditional variance | 0.006392 | 0.006251 | 0.006022 |
| total variance | 0.006412 | 0.006286 | 0.006050 |

32-window 子集同样用 seed=0、MC=20、p=1 复现：Stage B 的 mixture NLL=-2.3007、
CRPS=0.0448、Energy=29.15；Stage C 为 -2.5627、0.0363、23.86；
C-no-loading 为 -2.5275、0.0371、24.44。

这是 staged val 子集，不是正式全量结果。Stage C 相对 B 在 NLL/CRPS/Energy/MSE
上更好；C-no-loading 与 C 为混合结果（C 的 NLL/CRPS/Energy/MSE 更好，
no-loading 的 Variogram 略低、90% coverage 略接近 nominal）。latent-induced
variance 远小于 decoder conditional variance；总方差基本由 decoder 条件方差构成。

## 7. Global factor 诊断

- Stage C staged best（epoch 1）单窗口：
  global prior var=1.0035、posterior var=0.9871、global KL per dim=0.0052、
  loading RMS=0.0423、global covariance contribution=0.0193，
  local posterior var=0.5585。
  即 global factor 几乎未从 prior 更新。
- 此前 hierarchical debug checkpoint（20 epochs）：
  global posterior var≈0.625、loading RMS≈0.0309、global covariance
  contribution≈0.00568；global KL 虽然活跃，但边际方差贡献相对 local 仍小。

## 8. 仍待完成

1. 下载完整 train/val/test 数据，构建完整 19,038-window train manifest，并计算
   train-only IR stats；
2. 重新训练 local/hierarchical 并检查新的 MC validation 与 early stop（新协议
   已实现，但 B/C 旧 checkpoint 尚未在新协议下重训；仍需更多数据和学习率/KL/
   正则调整）；
3. 在完整数据上完成正式 Stage A/B/C 训练（80-epoch 配置已存在，尚不能开工）；
4. 完成 K=4/16、no-loading、no-reconstruction、缺失模态等正式消融；
5. 在完整 val/test 上用 MC=20 做最终概率评估和论文级表格/图；
6. scale-up Stage A pilot（1,254 train events，debug job 1304）已完成，并在完整
   1293-window val 上复核：MSE=450.47、MAE=9.086、CSI16=0.7688；可作为后续
   scale-up A2/B/C 的更强确定性初始化/对照。
