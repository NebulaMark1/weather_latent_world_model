# 消融与对照配置

主配置：

| 配置 | 模型 |
| --- | --- |
| `configs/deterministic.yaml` | A：multimodal deterministic RSSM |
| `configs/local_rssm.yaml` | B：multimodal Local Gaussian RSSM |
| `configs/hierarchical_rssm.yaml` | C：multimodal Hierarchical Gaussian RSSM（K=8） |

额外配置：

- `ablation_vil_only_deterministic.yaml`、`ablation_vil_only_local.yaml`、
  `ablation_vil_only_hierarchical.yaml`：只把 `input_modalities` 设为 `[vil]`，
  仍使用相同的三模态事件 manifest；用于隔离 IR 输入缺失的影响。
- `ablation_hier_k4.yaml`、`ablation_hier_k16.yaml`：global factor 维度 K=4/16；
  K=8 对应主 hierarchical 配置。
- `ablation_hier_no_loading.yaml`：设置 `model.use_global_loading: false`，global
  factor 仍存在并参与 global KL/采样，但不通过 loading 影响 local z。
- `ablation_no_recon_deterministic.yaml`、`ablation_no_recon_local.yaml`、
  `ablation_no_recon_hierarchical.yaml`：关闭历史 VIL reconstruction。

这些配置共享同一 train/val/test split、encoder/fusion/ConvGRU/decoder 规模
（VIL-only 配置按设计减少 encoder 分支）。正式消融训练和结果仍待完整数据；
模态缺失测试：`evaluate.py` / `evaluate_probabilistic.py` 支持
`--drop-modalities`；缺失模态 input 在 normalized space 置零，并在 fusion 中
通过 `modality_mask` 排除；正式对比结果待跑。

## 初步 debug 结果（2026-12-18）

在同一个真实 partial-VIL debug split（64 train / 20 val events）上，使用
相同 seed、epoch=20、batch=4、优化器/调度器，仅改变输入 modality：

| 模型 | encoded MSE | MAE | threshold-16 CSI | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| multimodal deterministic | 243.95 | 7.006 | 0.7166 | 0.8336 | 0.8361 | 0.9970 |
| VIL-only deterministic | 246.78 | 7.055 | 0.7144 | 0.8417 | 0.8253 | 1.0199 |

两者非常接近；该数据规模太小，不能据此判断 IR 模态的价值。正式消融必须在
完整 2018 train 和正式 2019 val/test split 上重新运行；当前结果只验证了
VIL-only 配置和数据/训练路径。

## 正式 staged VIL-only 消融（2026-12-18）

在官方 staged manifest（train 537 / val 431 events）上，使用与 Stage A
deterministic 相同的 seed、20 epochs、256-window validation 和 early stopping；
唯一差异是 input_modalities 从三模态改为 `[vil]`：

| 模型 | encoded MSE | MAE | threshold-16 CSI | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A multimodal | 507.09 | 9.808 | 0.7472 | 0.8300 | 0.8822 | 0.9409 |
| VIL-only deterministic | 505.03 | 9.883 | 0.7470 | 0.8334 | 0.8782 | 0.9490 |

两者几乎持平；VIL-only 的 MSE 略低，但 MAE/CSI/SUCR/BIAS 略差。这说明在该
staged 数据规模上 IR 模态没有得到可辨识的增益；它也与此前的内部 val 缺失模态
结果方向一致。仍需在完整 2018 train 和正式 test 上验证。

## 正式 staged no-reconstruction 消融（2026-12-18）

同一官方 staged manifest 和 Stage A 训练协议，关闭历史 reconstruction：

| 模型 | encoded MSE | MAE | threshold-16 CSI | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A multimodal（recon） | 507.09 | 9.808 | 0.7472 | 0.8300 | 0.8822 | 0.9409 |
| No reconstruction | 513.20 | 9.866 | 0.7458 | 0.8287 | 0.8818 | 0.9398 |

无 reconstruction 在各项指标上都略差；辅助历史 reconstruction 在该 staged 数据上
有小幅但一致的帮助。仍需完整数据复验。

## 正式 staged no-loading hierarchical 消融（2026-12-18）

Stage C 与 no-loading 版本都从 Stage B best 初始化，使用同一 staged manifest、
seed 和 20-epoch 协议；唯一差异是关闭 global loading：

| 模型 | NLL | MSE | MAE | CSI16 | POD | SUCR | BIAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage C（loading） | -2.1037 | 535.56 | 11.578 | 0.7069 | 0.8943 | 0.7714 | 1.1594 |
| No loading | -2.0905 | 553.76 | 11.608 | 0.7130 | 0.8793 | 0.7903 | 1.1127 |

两者都在 epoch 1 被选为 best、epoch 7 early stop；no-loading 的 NLL/MSE 略差，
但 threshold CSI/SUCR/BIAS 略好，结果混合。两个 checkpoint 的 global KL 都
很小（约 0.005），global 分支均未充分训练，因此不能据此判断 global loading
是否有益；需要完整数据与稳定训练协议复验。

## 缺失模态结果（内部 2018 val，非正式）

在内部 2018 Stage A 最终 checkpoint（best epoch 20）上，对 321 个内部 val
windows 做评估；缺失模态 input 在 normalized space 置零并由 fusion mask 排除：

| 缺失模态 | encoded MSE | MAE | threshold-16 CSI | POD | SUCR |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 244.41 | 7.239 | 0.7539 | 0.8552 | 0.8642 |
| VIL | 1293.48 | 20.259 | 0.2837 | 0.3948 | 0.5022 |
| IR069 | 249.07 | 7.295 | 0.7526 | 0.8504 | 0.8674 |
| IR107 | 250.23 | 7.392 | 0.7488 | 0.8561 | 0.8566 |

VIL input 缺失造成明显退化；去掉 IR069/IR107 有较小幅度的退化/波动。
这与 VIL-only 消融的观察方向一致；内部 2018 val 仍不是正式 2019 val，正式
缺失模态实验待正式 checkpoint。
