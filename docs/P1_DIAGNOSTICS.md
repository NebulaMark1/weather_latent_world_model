# P1 评价与诊断基础设施（2026-12-19 审查后）

1343/1356 已完成；1344 也已完成。本文件记录 evaluation/diagnostic 修复、
评价协议和稳定性发现。旧 128-window 结果仍保留为探索性结果。1344 完成后的
独立事件结果和任务定义见 `P1_STATUS_20261219.md`，最终交互和跨模型结果见
`P1_FINAL_RESULTS.md`；C-no-loading regional 的独立评估（job 1378）已完成。
P2.0 shared-noise 结果见 `P2_0_RESULTS.md`。

## 1. Shared-noise 解析概率评价

### 1.1 实现

对 A2 且 `shared_noise_rho > 0`，`evaluate_probabilistic.py` 不再用
independent conditional variance。区域均值分布为 Gaussian：

```text
mu_R = sum_i mu_i / N
var_R = (1-rho) * sum_i sigma_i^2 / N^2
      + rho * (sum_i sigma_i)^2 / N^2
```

并对该 Gaussian 区域分布计算：

- analytic CRPS / NLL；
- analytic coverage 0.5 / 0.9；
- analytic interval width；
- PIT histogram；
- analytic predictive variance；
- analytic predictive MSE / MAE；
- analytic spread-skill ratio。

`analytic_spread_skill_ratio` 使用
`sqrt(mean(analytic_predictive_variance)) /
sqrt(mean(analytic_squared_error))`。原有 empirical 指标仍保留。

### 1.2 单元测试

新增测试覆盖：

- shared-noise analytic 在 rho=0 与 independent A2/mixture 结果一致；
- rho=1 的解析区域方差满足 `(sum sigma / N)^2`；
- Monte Carlo 区域方差随样本数收敛到解析方差；
- 单像素边际分布在所有 rho 下不变（pixel region 方差恒为 sigma^2）。

CPU smoke：A2 1-window shared-noise analytic 区域指标可正常输出。

## 2. 独立评价事件子集

脚本：`scripts/build_eval_subsets.py`；结果：`outputs/p1-diagnostics/eval_subsets/`。

selection subset 按训练时
`SEVIRWindowDataset(max_windows=256, seed=0)` 的同一 pandas sample 复现；
selection events 取其中出现过的所有 event，并把它们整体排除出 calibration 和
independent events。剩余事件按 seed=0 固定随机划分：前 1/3 为 calibration，
后 2/3 为 independent。

| subset | events | windows | 用途 |
| --- | ---: | ---: | --- |
| selection | 213 | 256（实际训练选择用） | 不用于新评价 |
| calibration | 72 | 216；one-per-event 72 | rho 选择 |
| independent eval | 146 | 438；one-per-event 146 | 最终固定评价 |

交集审计：

- selection ∩ calibration events = 0；
- selection ∩ independent events = 0；
- calibration ∩ independent events = 0；
- 旧 128-window 子集的 114 个 event 全部落入 selection events，128/128
  windows 也与 selection windows 重叠，因此旧结果仅作探索性。

实际的 window_id/event_id 均保存于该目录；`calibration_windows_one_per_event.csv`
和 `independent_eval_windows_one_per_event.csv` 用于后续控制计算量、按 event
聚合的正式评价。旧 128-window 之外的全量窗口清单也保留。

**修正记录（2026-12-19）**：初始 one-per-event 抽样对每个 event group 重置
相同的 `random_state=0`，导致所有事件都选到 `start_frame=24`。已改为跨事件
均衡分配 start_frame + 持续随机数 tie-break；event 分组保持不变。新的分布：

- calibration：0/12/24 各 24 个窗口（72 events）；
- independent：0/12/24 分别为 48/49/49 个窗口（146 events）。

修正前固定末窗口版本保存为
`*_windows_one_per_event_lastframe.csv`，旧 calibration 结果保存在
`a2-shared-noise-calibration-lastframe/`，仅作固定末窗口对照；新
`balanced` calibration 正在重新运行。Bootstrap 前会严格检查四组事件的
event/window_id 完全一致，不再静默取交集。

`evaluate_event_metrics.py` 的 `--max-windows` 默认值也已修正：显式指定
`--manifest-csv` 时默认读取 manifest 中全部窗口（independent 为完整 146
events / 146 windows）；只有未提供 manifest 时才保留旧 128-window 的
兼容性 fallback。旧的、使用 128-window 默认值的评估任务已停止并重新排队。

rho 选择协议（预注册）：在 calibration events 的 one-per-event 子集上，
以 scales [8,32,64] 的 analytic regional CRPS 的平均值最小为主标准；coverage
和 spread-skill 作为解释性指标，不用 coverage 单独选 rho。选定后在
independent events 上固定 rho，不再调整。

**固定末窗口对照**（修正前，全部 start_frame=24；仅作 control，不作为最终
rho 选择）：

| rho | mean analytic CRPS | r=64 CRPS | r=64 coverage 0.9 | r=64 spread-skill |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.027842 | 0.022313 | 0.0635 | 0.0260 |
| 0.001 | 0.027531 | 0.021806 | 0.1275 | 0.0501 |
| 0.01 | 0.026336 | 0.020310 | 0.3412 | 0.1380 |
| 0.05 | 0.024434 | 0.018492 | 0.6468 | 0.3041 |
| 0.10 | 0.023452 | 0.017779 | 0.7944 | 0.4293 |
| 0.25 | 0.022471 | 0.017439 | 0.9245 | 0.6780 |
| 0.50 | **0.022438** | 0.018075 | 0.9623 | 0.9585 |

按旧的固定末窗口结果，预注册平均 CRPS 标准会选到 **rho=0.5**，但 0.25 与 0.5 的平均 CRPS 差值
仅约 3.3e-5，十分接近；0.5 的 r=64 coverage 已过覆盖（0.962），而 0.25
的 r=64 CRPS 更低且 coverage 更接近 nominal。该选择不能再作为最终结果；
新的 balanced calibration 结果将用于独立事件主评价，0.25 仍保留为敏感性
对照。

**Balanced calibration 结果**（修正后，0/12/24 均衡；72 events）：

| rho | mean analytic CRPS | r=64 CRPS | r=64 coverage 0.9 | r=64 spread-skill |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.028119 | 0.022472 | 0.0642 | 0.0295 |
| 0.001 | 0.027805 | 0.021961 | 0.1265 | 0.0528 |
| 0.01 | 0.026591 | 0.020440 | 0.3315 | 0.1415 |
| 0.05 | 0.024639 | 0.018568 | 0.6359 | 0.3108 |
| 0.10 | 0.023616 | 0.017813 | 0.7854 | 0.4386 |
| 0.25 | 0.022551 | **0.017383** | 0.9163 | 0.6925 |
| 0.50 | **0.022433** | 0.017934 | 0.9637 | 0.9790 |

Balanced calibration 再次按预注册平均 CRPS 选到 **rho=0.5**；0.25 的 r=64
CRPS 仍更低，coverage 更接近 nominal。最终独立评价以 rho=0.5 为主，rho=0.25
为敏感性对照；没有任何 independent 结果参与 rho 选择。

## 3. Signed spatial projection

实现：`sevir_hwlm/metrics/projections.py`、`scripts/evaluate_signed_projections.py`。

方向：

1. `mean`
2. `left_minus_right`
3. `top_minus_bottom`
4. `center_minus_surround`（center 为 tile 的中央 50% rows/cols）

差值投影的正负区域分别按有效像素数归一化，正值权重和 +1、负值权重和 -1；
任一必要区域无有效像素则跳过。支持 scales = [8, 16, 32, 64, 128]。

对每个 rollout 计算 projection mean 和 conditional variance；对 A2 shared
noise 使用解析形式：

```text
projection_var =
    (1-rho) * sum_i(w_i^2 sigma_i^2)
    + rho * (sum_i(w_i sigma_i))^2
```

用已有 Gaussian mixture analytic 函数计算 CRPS、coverage、interval width、
PIT、predictive variance、spread-skill、MSE/MAE。计划评估：

- A2；A2 shared noise（calibration 选定 rho）；
- C original；C + regional U-CRPS；
- C-no-loading original；C-no-loading + regional U-CRPS；
- C global_mean_only intervention。

目前完成实现与 A2 CPU smoke；正式独立事件结果待 C-no-loading 与 rho 选择完成。
已增加 `--event-out` 逐事件 JSONL（含 event_id、window_ids、各 projection/scale
的 analytic CRPS/coverage/width/variance/MSE/MAE/spread-skill），可直接输入
`paired_event_bootstrap.py` / `interaction_event_bootstrap.py`。同时主 evaluator
和 event metrics 的输出均记录实际 window_id/event_id；bootstrap 脚本在计算前
严格校验 event 集合与 window 集合一致，不允许静默取交集。

**预注册统一汇总指标**：`signed_composite_analytic_crps` 定义为三个非均值
方向（`left_minus_right`、`top_minus_bottom`、`center_minus_surround`）与
scales [8,16,32,64,128] 的 15 个 analytic CRPS 的等权平均。分方向、分尺度
结果全部保留；若某事件缺少任一必要分量，composite 记为缺失并报告，不静默
使用不完全平均。所有 15 个分量都用 `math.isfinite()` 检查，NaN/Inf 同样
计入缺失。paired/interaction bootstrap 以该 composite 作为统一汇总
指标之一。

## 4. C 训练稳定性诊断

### 4.1 Trainer 记录修复

已修改 `WorldTrainer` 的 AMP step 语义：

- `global_step`/scheduler 只在有效 optimizer update 时推进；
- `batches_done`/`batches_read_total` 单独记录读取 batch 数；
- 新增 `skipped_optimizer_steps_total`、`nonfinite_grad_steps_total`；
- 每个 epoch 记录 `optimizer_updates_epoch`、`batches_read_epoch`、
  `skipped_optimizer_steps_epoch`、`nonfinite_grad_steps_epoch`、
  `grad_norm_finite_mean`、`scaler_scale`。

同时新增 validation `region_crps` / `region_crps_r*`（full-region analytic
Gaussian-mixture CRPS，scales 默认 [8,32,64]），并单独保存
`best_region.pt` 和 `best_region_metric/epoch`；主模型选择仍按原 NLL 协议，
`best_region.pt` 仅作诊断性对照。

现有 C 任务是旧 trainer 启动的，因此它们的 exact AMP skipped-step 历史无法
恢复；但 checkpoint scaler state、日志 gradient spikes 和 validation 曲线可
用于诊断。新训练任务将自动记录上述字段。

### 4.2 初步观察

从现有 C original/regional 日志与 checkpoint：

- 两者都 best epoch=2、epoch8 early stop；训练 NLL 继续下降，但 validation
  NLL 强烈波动（如 C original epoch4 val NLL ≈ -0.69，epoch6 ≈ -2.36）；
- C original/regional 的 AMP scaler 从 best checkpoint 的 512 降到 latest
  checkpoint 的 64；C-no-loading original 的 scaler 约 128；说明启用 global
  loading 的 C 训练发生了多次 AMP backoff/不稳定；
- C original best→latest 的 pred_logvar 下钳位比例从约 0.81% 升到约 5.15%，
  latent variance 均值约从 4.7e-5 降到 2.6e-5；best epoch 后的 val 退化不是
  单纯“模型没有学到”，而与优化/缩放不稳定和概率分布漂移同时出现；
- C regional best→latest 的 pred_logvar 下钳位比例从 0% 升到约 3.9%，
  decoder variance 从约 0.0056 升到 0.0121，scaler 也从 512 降到 64；
- C-no-loading original 的 validation NLL 目前优于 C original（best 约
  -2.63 vs -2.40），但这只是当前早期运行的观察，需在完整独立事件评价后
  判断。

### 4.3 lambda_region 梯度量级

脚本：`scripts/diagnose_lambda_gradients.py`。已重写为直接调用
`WorldModelTrainer._regional_loss`（保持有效区域 mask、scales=[8,32,64]、
weights=[1,1,1] 与求和方式一致），使用 calibration one-per-event 中至少
16 个不同事件，并输出每个模块的 gradient ratio/cosine 的 median、Q25/Q75、
负相关比例。16-event GPU 审计 job 1369 已提交。

16-event 审计结果（regional/forecast gradient norm ratio 的中位数）：

| module group | C original | C+regional | C-no-loading original |
| --- | ---: | ---: | ---: |
| global prior | 0.167 | 0.183 | — |
| global posterior | 0.172 | 0.248 | — |
| loading prior | 0.257 | 0.260 | — |
| loading posterior | 0.159 | 0.229 | — |
| local mean | 0.184 | 0.140 | 0.156 |
| local logvar | 0.137 | 0.173 | 0.184 |
| decoder mean | 0.171 | 0.155 | 0.101 |
| decoder logvar | 0.003 | 0.003 | 0.008 |

之前的 1-window、单尺度快速检查得到 2–5%，该结果不能代表完整 Trainer
regional loss。正式审计中多数模块的中位数约为 0.10–0.26；decoder logvar
很小且 cosine 多为负（负相关）。因此当前没有证据支持把 `lambda_region`
提高一个数量级，未调整 lambda。C-no-loading original 的 global/loading
模块不参与前向，因此显示为 `—`。

### 4.4 A2 shared-noise 的尺度依赖（balanced calibration，初步）

以下来自 72 个 balanced calibration events（不是 independent 结果，只用于
尺度依赖诊断；独立结果待 job 1370）：

| rho | scale | analytic CRPS | coverage 0.9 | spread-skill |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 0.03442 | 0.2973 | 0.1188 |
| 0 | 16 | 0.03188 | 0.1680 | 0.0672 |
| 0 | 32 | 0.02746 | 0.1009 | 0.0421 |
| 0 | 64 | 0.02247 | 0.0642 | 0.0295 |
| 0.25 | 8 | 0.02892 | 0.8184 | 0.4804 |
| 0.25 | 16 | 0.02552 | 0.8422 | 0.5240 |
| 0.25 | 32 | 0.02135 | 0.8775 | 0.5989 |
| 0.25 | 64 | 0.01738 | 0.9163 | 0.6925 |
| 0.50 | 8 | 0.02806 | 0.8964 | 0.6690 |
| 0.50 | 16 | 0.02497 | 0.9157 | 0.7380 |
| 0.50 | 32 | 0.02131 | 0.9395 | 0.8459 |
| 0.50 | 64 | 0.01793 | 0.9637 | 0.9790 |

初步尺度依赖：rho=0 的 coverage 随尺度增大迅速下降；rho=0.25/0.5 的
coverage 随尺度增大改善，spread-skill 也增大；analytic CRPS 在所有 rho 下
随尺度增大而下降。rho=0.5 在较大尺度有接近/超过 nominal 的 coverage，
但不能据此重新选择 rho；最终仍按 calibration 固定的 0.5 为主、0.25 为敏感性
对照。

## 5. Interaction bootstrap

新增脚本 `scripts/interaction_event_bootstrap.py`，按 event_id 对齐四个
event-metric JSONL：

```text
interaction = (C_region - C_original) - (Noload_region - Noload_original)
```

对每个指标做 5000 次 paired event bootstrap，输出 interaction mean 和 95% CI。
需要等 C-no-loading regional 完成，并对四个模型在同一个独立事件 manifest 上
生成 event metrics 后运行。
计算前会验证四份文件的 event_id 集合和各 event 的 window_ids 完全一致；
不一致直接报错，不会静默取交集。Signed projection 的逐事件 JSONL 使用同一
验证协议。
读取 JSONL 时会拒绝重复 event_id，并要求 `n_windows == len(window_ids)`；
`scripts/audit_evaluation_outputs.py` 会对照独立 manifest 检查 event/window
集合完全匹配、事件数（146）以及每个指标的有效事件数和缺失原因。

第一个正式独立结果（C original event metrics）已通过上述审计：

- 146/146 events、146/146 windows 与 independent manifest 完全一致；
- `n_windows == len(window_ids)` 全部通过；
- 4 个事件（S805989、S813578、S822718、S837764）的 mixture NLL /
  ensemble CRPS 为非有限值，且 analytic 区域指标缺失；其余 142 个事件有效；
- 这些事件仍输出 MSE 等可用字段，逐指标的有效/缺失计数和缺失示例已写入
  `c_original.audit.csv`；bootstrap 前会按指标报告有效事件数，不会静默把它
  当成 146 个有效事件。

### 2.1 目标有效性原始数据审计与统一修正

脚本：`scripts/audit_event_target_availability.py`。对 independent 的 146 个
window 直接读取 VIL 原始 HDF5，结果：

- 4 个事件的目标未来 12 帧**全部完全缺失**：S805989、S813578、S822718、
  S837764；逐帧有效像素均为 0，未来 12 帧 VIL 缺失比例均为 100%；
- 另有 12 个事件存在部分目标缺失（但仍有有效目标像素），不进入“完全缺失”
  列表；
- 上述 4 个事件的输入缺失比例分别为 100%、38.46%、100%、7.66%；
- 使用 A2、C original、C+regional、C-no-loading original、C-no-loading
  regional 的 best checkpoint 对这 4 个窗口逐前向检查，所有输出张量
  （pred_mean/pred_logvar/recon 等）均为有限值，没有发现模型输出 NaN/Inf；
- 因此异常来自目标完全缺失，不是模型数值溢出。

统一规则：一个 event 的所有未来目标帧均无有效像素时，该 event 的所有数值
评价指标统一记为缺失，不允许 MSE/MAE 以 0 误差参与统计。脚本
`scripts/apply_target_validity.py` 对已有 event JSONL 做离线修正，保留完整
146 事件清单、event_id/window_id、有效性标记与
`missing_reason="target_completely_missing"`。C original/regional/no-loading
original 的已存在 event 文件已生成 `*_valid.jsonl`，审计显示每个指标有效
事件数为 142、缺失 4。

## 6. Completed evaluation plan

1. balanced calibration events 的 A2 rho 网格已完成；预注册标准选定 rho=0.5，
   0.25 作为敏感性对照；
2. A2 rho=0/0.25/0.5 的 independent main/event metrics/signed projections
   已完成（job 1370）；
3. C original/regional/no-loading original 的 event metrics（job 1367）与
   signed projections（job 1368）、以及 C original/regional 的
   global_mean_only 均已完成；
4. 16-event、Trainer-equivalent lambda gradient audit（job 1369）已完成；
5. C-no-loading regional 训练及独立 event metrics/signed projections
   （job 1378）已完成；
6. 四个 C/no-loading 组的 architecture interaction、global sampling
   interaction，以及 signed projection 的 paired event bootstrap 已完成；
7. 结果已汇总到 `P1_FINAL_RESULTS.md`。
