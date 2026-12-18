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
模态缺失输入测试尚未实现。
