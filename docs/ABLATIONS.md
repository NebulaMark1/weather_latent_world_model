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

## 初步缺失模态结果（2026-12-18）

在内部 2018 Stage A checkpoint（best epoch 4）上，对 4 个内部 val windows
做 CPU 评估；缺失模态 input 在 normalized space 置零并由 fusion mask 排除：

| 缺失模态 | encoded MSE | MAE | threshold-16 CSI | POD |
| --- | ---: | ---: | ---: | ---: |
| none | 295.26 | 7.895 | 0.6815 | 0.8220 |
| VIL | 1405.10 | 23.065 | 0.2530 | 0.5813 |
| IR069 | 297.13 | 7.881 | 0.6855 | 0.8203 |
| IR107 | 298.53 | 7.875 | 0.6859 | 0.8258 |

VIL input 缺失造成明显退化；去掉 IR069/IR107 在这个小样本上影响很小。
这与 VIL-only 消融的观察方向一致，但样本只有 4 个 windows，不能作为正式结论。
