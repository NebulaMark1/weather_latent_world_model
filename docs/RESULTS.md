# 实验结果摘要（2026-12-18）

本文件汇总当前已经完成的可复核结果。所有训练/评估均在真实 SEVIR 数据上完成；
未完成的正式实验在末尾列出。中间产物位于 `outputs/`，详细过程记录见
`docs/VALIDATION.md`、`docs/ABLATIONS.md`、`docs/M3_PLAN.md` 和 `docs/M4_PLAN.md`。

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
- 当前测试总数：**63 个 pytest 全部通过**。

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
- 另外用 current trainer validation 只对一个 latent sample 计算 NLL，
  没有使用配置中的 `training.val_mc_samples=20`；正式训练前需明确验证采样协议。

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

## 6. 概率评估（官方 staged val，32-window 子集，MC=20）

| 指标 | Stage B local | Stage C hierarchical |
| --- | ---: | ---: |
| mixture NLL | -2.3007 | -2.5627 |
| mean-component NLL | -2.2813 | -2.5366 |
| CRPS ensemble | 0.0448 | 0.0363 |
| coverage 0.5 / 0.9 | 0.6065 / 0.8647 | 0.6679 / 0.9046 |
| Variogram | 21.05 | 19.19 |
| Energy Score | 1682.69 | 1163.76 |
| error-uncertainty Pearson | 0.5585 | 0.5748 |

这是 32-window 子集，不是正式全量结果。Stage C 的概率指标优于 Stage B，但
full-val deterministic MSE/CSI 仍差于 Stage A。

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
2. 解决 local/hierarchical 的验证 NLL 退化/early stop 问题（更多数据、稳定的
   validation 采样协议、学习率/KL/正则调整）；
3. 在完整数据上完成正式 Stage A/B/C 训练（80-epoch 配置已存在，尚不能开工）；
4. 完成 K=4/16、no-loading、no-reconstruction、缺失模态等正式消融；
5. 在完整 val/test 上用 MC=20 做最终概率评估和论文级表格/图；
6. 当前 scale-up Stage A pilot（1,254 train events，debug job 1304）正在运行，
   结果出来后与 537-event pilot 比较数据规模影响。
