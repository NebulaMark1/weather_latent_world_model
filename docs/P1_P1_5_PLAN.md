# P1 / P1.5 / P1.6 执行计划与当前状态

更新日期：2026-12-19。P0 扩展结束；当前主线转为
**Representation → Calibration → Observation Update**。

## P1：A2 与受控基础模型

### A2 定义已实现

- `A2GaussianWorldModel`：确定性 prior/posterior/transition + Gaussian decoder；
  无 latent sampling、无 latent KL。
- 训练损失：forecast Gaussian NLL + `lambda_recon` × reconstruction Gaussian NLL。
- validation：单次 deterministic backbone forward，解析 Gaussian NLL/CRPS；
  不重复 latent rollout 做模型选择。
- 配置：`configs/a2_gaussian.yaml`、`configs/pilot_a2_gaussian.yaml`。
- A2 checkpoint 从 Stage A 1254-event checkpoint 初始化；新增 decoder logvar
  heads 会重新初始化，其余共享主干复用。

### P1 训练协议

- 数据：`dev_scale1254`（train 1,254 events / 3,762 windows；val 431 events）。
- Stage A 初始化：`outputs/stage-a-scale1254-v1/best.pt`。
- 初始 baseline：A2 / B / C / C-no-loading；每项训练预算与 validation subset
  对齐，模型选择使用同一协议。
- P1 首次训练任务：A2 原版（LR=1e-4）已完成（best epoch=12，epoch 18 early
  stop），结果见 `P1_RESULTS.md`；后续运行 LR=3e-5 与 1e-4 对照。
- B/C/C-no-loading 的相同阶段配置已建立；C/C-no-loading 首轮已启动；旧
  A→B→C chain 只作探索。

### Stage A 复核结果

1,254-event Stage A 在完整 1293-window val：

- MSE=450.47
- MAE=9.086
- CSI16=0.7688

相比 537-event Stage A（507.09 / 9.808 / 0.7472）更强，作为后续共同初始化。

## P1.5：U-statistic Gaussian-mixture CRPS

### 训练损失

新增独立函数 `gaussian_mixture_crps_u_statistic`：

- `first = mean_i A(mu_i-y, sqrt(var_i))`；
- `pair = sum_{i != j} A(mu_i-mu_j, sqrt(var_i+var_j)) / (S(S-1))`；
- `loss = first - 0.5 * pair`，不 clamp 到非负；
- S>=2；保留 component mean/variance 梯度；
- 现有 `gaussian_mixture_crps` 保留为评估函数，定义不变。

### Trainer 支持

- 支持 `training.train_mc_samples`；B/C 训练中每条 rollout 独立 forward，
  原 始 NLL/KL/recon 项按 MC 平均。
- 支持 `lambda_region` 和 `region_loss_scales/weights`；
  `regional_crps_type` 支持 `u_statistic`、`finite_mixture`、`gaussian`。
- 区域损失在每条 rollout 输出的 latent mean/logvar 上先聚合到区域，再计算
  differentiable Gaussian-mixture CRPS；不使用 `.item()` 聚合。
- A2 regional loss 使用单 Gaussian 解析 CRPS（S=1），不重复 backbone。
- 训练日志新增 `region_loss` 与各尺度 `region_loss_r*`。
- validation 新增 regional CRPS 与 `best_region.pt` 辅助 checkpoint；主选择仍
  保持原 NLL 协议。
- 第一批配置：
  - `pilot_a2_gaussian_region.yaml`
  - `pilot_c_mc2.yaml` / `pilot_c_region_u_mc2.yaml` /
    `pilot_c_region_finite_mc2.yaml`
  - `pilot_cnoload_mc2.yaml` / `pilot_cnoload_region_u_mc2.yaml`
  - `pilot_b_mc2.yaml` / `pilot_b_region_u_mc2.yaml`
- 初始 `lambda_region=1.0`，尺度 [8,32,64]；这是初始占位值，下一步需根据
  gradient/region loss 量级审计后再确认。
- 随机偏移区域划分尚未实现；先完成固定 tile 的受控实验。

### 单元测试

- U-statistic 对相同 component 分布与单 Gaussian CRPS 一致；
- S=1 拒绝；component mean/variance 梯度有限且非零；
- 合成 Gaussian latent + decoder std=0.1 + target~N(0,1) 实验中，
  finite mixture CRPS 的最优 latent dispersion 小于 U-statistic，且 U-statistic
  接近理论最优（S=2/4）；
- trainer 的 hierarchical regional U-loss 与 A2 regional Gaussian loss smoke；
- regional U-loss 可把梯度传到 encoder/transition/prior/posterior/decoder/
  global prior/posterior/loading prior/posterior。

### 实验矩阵（部分已运行/排队）

第一轮优先：

1. A2 original
2. C original（MC 匹配）
3. C-no-loading original（MC 匹配）
4. C + multi-scale regional U-CRPS
5. C-no-loading + multi-scale regional U-CRPS

补充：

6. B original
7. B + regional U-CRPS
8. A2 + regional Gaussian CRPS
9. C + ordinary finite mixture regional CRPS

保持相同 MC、训练预算、初始化和 validation 选择；必要时加入相同 MC、
`lambda_region=0` 的对照。评价使用 P0.4 全部指标，并区分 event sampling、
training seed 与 latent MC 误差。

当前训练状态：

- A2 original：`outputs/a2-scale1254-lr1e4-v1/`，训练与完整 val 评估完成；
  结果见 `P1_RESULTS.md`；
- C original（MC=2, lambda=0）：`outputs/c-mc2-scale1254-b2-v1/`，batch=2
  background 已 early-stop（best epoch 2）；
- C + regional U-CRPS（MC=2）：`outputs/c-region-u-mc2-scale1254-b2-v1/`，
  batch=2 background 已 early-stop（best epoch 2）；
- C-no-loading original（MC=2）：`outputs/cnoload-mc2-scale1254-b2-v1/`，
  batch=2 background 已完成（epoch 9 early stop，best epoch 3）；
- C-no-loading + regional U-CRPS（MC=2）：
  `outputs/cnoload-region-u-mc2-scale1254-b2-v1/`，batch=2 background
  运行中（job 1344）；
- 之前 batch=4 的 C/C-no-loading MC=2 任务在 31.4 GB GPU 上 OOM；
  batch 差异是当前训练预算匹配的限制，后续需要 gradient accumulation 或
  更省内存的 regional loss 实现来对齐有效 batch size；
- 128-window regional 探索性评估 job 1356 已完成，用于比较 C original 与
  C + regional U-CRPS；新独立事件评价协议见 `P1_DIAGNOSTICS.md`；
- B / finite-mixture / A2+regional 尚未提交。

## P1.6：Shared-noise inference-only control

计划在不改 backbone、不重新训练的情况下，对 A2 预测分布加入共享空间噪声：

`Y_i = mu_i + sigma_i * (sqrt(1-rho) epsilon_i + sqrt(rho) g)`；

每个 lead 独立采样 g；rho 网格 [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5]；
解析区域方差为

`Var_R = (1-rho) sum_i(sigma_i^2)/N_R^2 + rho (sum_i(sigma_i))^2/N_R^2`。

保持逐像素均值和方差不变，作为“简单共享相关性”对照，检验学习型 latent
在区域概率和跨区域更新上的额外价值。evaluator 已实现
`--shared-noise-rho`（A2 only）与解析 `regional_shared_noise_variance`
helper；128-window rho 网格已完成（job 1346）。修正后的 shared-noise 结果：
A2 r=64 coverage 从 0.059（rho=0）
提升到 0.878（rho=0.25），regional CRPS 0.0190→0.0152，pixel MSE 不变；
详见 `P1_RESULTS.md` 的 4.1 节。
共享噪声解析路径、独立事件子集、signed projection 和 C 稳定性诊断见
`P1_DIAGNOSTICS.md`。

## P2 / P3

保留既有 partial-observation、masked reconstruction、cross-region update 计划；
P2/P3 工程实现可与 P1.5 并行。P3 中保留 A2 shared-noise 对照。
