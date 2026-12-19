# Milestone 5（概率评估与消融）实现状态

状态（2026-12-18）：概率指标工具和 MC evaluator 已实现并通过小规模 smoke；
正式 M3/M4/M5 训练、完整 val/test 评估和消融实验仍等待完整数据及正式训练。

## 评估约定

- 每个 MC sample 是一次完整的随机 rollout（observation posterior 和未来 prior
  都重新采样），`mc_samples` 默认取配置的 `evaluation.mc_samples=20`；
  `train_mc_samples=1` 不改变训练 loss。
- 确定性指标（MSE/MAE/CSI/POD/SUCR/BIAS）在 Gaussian mixture 的均值（平均组件
  mean）上计算；阈值仍在原始 encoded VIL scale 上评估。
- NLL：
  - `mixture`：equal-weight Gaussian mixture 的精确 NLL（按项目约定省略
    `0.5 log(2π)` 常数）；
  - `mean_component`：每个 component Gaussian NLL 的平均，作为诊断量。
- CRPS：
  - `ensemble`：每个 component 抽一个 VIL 场得到的 empirical ensemble CRPS；
  - `gaussian_mean`：每个 component 的解析 Gaussian CRPS 的平均（诊断量）。
- Coverage：empirical central interval coverage，默认 levels 0.5/0.9；
  reliability curve 仍待实现。
- Variogram Score：`p=0.5`，比较观测 `|y_i-y_j|^p` 与 forecast 的
  `E|X_i-X_j|^p`（Scheuerer & Hamill 2015 的标准形式，无 p 次根）；
  空间对同时在相邻/中等/远距离采样并包含两个方向，当前 384×384 网格有 672 对；
  missing pixel 使相关对失效，分数按选中对的 sum 汇报并记录 pair 数。
- 完整 uncertainty diagnostics 聚合和最终论文级表格/图属于后续 M5 工作。

## 已实现

- `sevir_hwlm/metrics/probabilistic.py`：Gaussian CRPS、empirical ensemble CRPS、
  Gaussian mixture NLL、ensemble coverage membership、Variogram Score；带单元测试。
- `scripts/evaluate_probabilistic.py`：对 local/hierarchical checkpoint 做 MC 评估，
  输出 deterministic metrics、threshold metrics、mixture/mean-component NLL、
  ensemble/Gaussian-mean CRPS、coverage 和 variogram score；默认 batch size 1
  以控制显存，并记录 MC 样本数。
- MC evaluator 同时输出 per-lead Pearson 相关和按预测不确定性分箱的 MAE：
  不确定性定义为 MC sample VIL fields 的 std，当前 bin 边界为
  `[0,0.01,0.02,0.05,0.1,0.2,0.5,1.0]`。2-window×2-sample debug smoke 中
  overall Pearson=0.476、mean error 随不确定性 bin 上升。
- MC evaluator 支持 `--reliability`：计算 nominal coverage 0.1..0.9 的
  reliability curve；2-window×2-sample debug smoke 中 coverage 约
  0.055..0.42，明显欠覆盖，需用正式 MC=20/正式模型重新评估。
- MC evaluator 每个 lead 输出 predictive std / predictive variance（MC sample VIL
  fields 的 population std），用于检查不同预报时效的预测方差；MC=1 的 CPU smoke
  中 std=variance=0、Pearson=None，符合单样本预期。
- 修复 Energy Score：默认 p=1 的 Euclidean distance（L2 范数的一次方），
  mask 保留有效像素，`max_pixels` 可确定性降采样；p=2 仅保留作对照。
  测试覆盖“均值相同但联合分布不同”的 ensemble，确认 p=1 可区分而 p=2 退化。
- 新增 `mixture_variance_decomposition` 和 MC evaluator 输出：
  `Var_s(component_mean)`（latent-induced）、`mean_s(component_variance)`
  （decoder conditional）以及 `total = latent + decoder`。
- validation 已实现 `training.val_mc_samples`：多条完整 stochastic rollout 的
  mixture mean / mixture NLL / ensemble CRPS，确定性指标使用 mixture mean；
  validation seed 固定且恢复训练 RNG。
- `scripts/summarize_evaluations.py`：把多个 deterministic/probabilistic eval
  JSON 汇总为 CSV/Markdown 对比表（NLL/CRPS/Variogram/Energy/coverage/
  threshold metrics）；已在 debug eval 文件上验证。
- `scripts/uncertainty_diagnostics.py`：单个 validation window 的 local/global
  variance、loading RMS、global covariance contribution、decoder variance 和
  PNG/NPZ 输出；用于 global uncertainty diagnostics 的第一版。
- 消融配置已准备：A/B/C 主配置、VIL-only deterministic/local/hierarchical、
  global K=4/16、no reconstruction、no global loading；清单见
  `docs/ABLATIONS.md`。`model.use_global_loading: false` 分支已有测试。
- 已完成一个受控 debug 消融：multimodal vs VIL-only deterministic（同 split/
  seed/epoch），两者指标非常接近；仅用于验证配置，正式消融仍待完整数据。
- 当前 85 个 pytest 通过。
- 小规模 smoke：
  - local debug checkpoint，2 windows ×2 samples：mixture NLL=-0.6798、
    ensemble CRPS=0.2655、variogram=295.7（n_pairs=672）；
  - hierarchical debug checkpoint，2 windows ×2 samples：mixture NLL=-0.8618、
    ensemble CRPS=0.2226、variogram=240.1；coverage 在只有 2 个样本时不可作为
    可靠结果，仅用于验证 pipeline。
- 8/18 更新后的公平 checkpoint 评估（同一 seed=0、MC=20、p=1 Energy Score）：
  - 32-window：Stage B NLL=-2.3007、CRPS=0.0448、Energy=29.15；
    Stage C NLL=-2.5627、CRPS=0.0363、Energy=23.86；
  - 128-window：Stage B NLL=-2.2054、CRPS=0.0428、Energy=27.45；
    Stage C NLL=-2.3741、CRPS=0.0359、Energy=23.29；
    C-no-loading NLL=-2.3464、CRPS=0.0364、Energy=23.72；
  - 128-window 上 latent-induced variance 约 2–4e-5，decoder conditional
    variance 约 6e-3，后者占绝大部分。
- 官方 staged val 的 32-window 子集、MC=20：
  - Stage B local：mixture NLL=-2.3007、CRPS ensemble=0.0448、coverage
    0.5/0.9=0.6065/0.8647、Variogram=21.05、EnergyScore=1682.69；
  - Stage C hierarchical：mixture NLL=-2.5627、CRPS ensemble=0.0363、coverage
    0.5/0.9=0.6679/0.9046、Variogram=19.19、EnergyScore=1163.76；
  - 这是 32-window 子集的非正式结果；Stage C 在概率指标上优于 B，但完整
    val/test 与正式消融仍待完成。
- 官方 staged val 的 VIL-only deterministic 消融（与 Stage A 同 seed/epoch）：
  MSE=505.03、MAE=9.883、CSI16=0.7470，与 multimodal Stage A
  （507.09/9.808/0.7472）几乎持平；IR 模态在该 staged 数据上增益不明显。
- 官方 staged no-reconstruction deterministic 消融：MSE=513.20、MAE=9.866、
  CSI16=0.7458，略差于 Stage A（507.09/9.808/0.7472）；辅助历史
  reconstruction 有小幅帮助。
- 官方 staged no-loading hierarchical 消融（从 Stage B best 初始化）：
  NLL=-2.0905、MSE=553.76、CSI16=0.7130；与 Stage C（-2.1037/535.56/0.7069）
  相比 NLL/MSE 略差但 CSI16/SUCR/BIAS 略好，结果混合；两者 global KL 都约
  0.005，global 分支均未充分训练。

## 仍待完成

- 在 Stage A/Local/Hierarchical 正式 checkpoint 上用固定 val/test 做完整
  MC=20 评估；当前全量 MC 评估可能较慢，需要确认吞吐/子集规模。
- 消融正式训练：Model A/B/C、VIL-only、不同 K、去掉 reconstruction/loading；
  模态缺失评估入口已实现（`--drop-modalities`），并在内部 Stage A 的 321 个
  val windows 上做了结果（VIL 缺失明显退化、IR 缺失影响小）；正式结果待跑。
- Uncertainty diagnostics：已能做单窗口 local/global variance、loading RMS、
  global covariance contribution、decoder variance 的图/数组输出，并在 MC
  evaluator 中给出误差—不确定性相关/分箱结果；完整 validation 集聚合和完整
  loading-map 报告仍待完成。
- 最终论文级表格/图。
