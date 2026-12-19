# Milestone 3（Local Gaussian RSSM）设计草案

状态（2026-12-18）：Milestone 1 数据检查、Milestone 2 真实 16 窗口 overfit 和
一轮 debug 训练已完成；本文件的 local Gaussian 组件、trainer 集成和 Stage A 权重加载
已实现并通过测试。官方 Stage A pilot 已完成（best epoch 19，full-val MSE=507.09、
CSI16=0.7472）；Stage B local pilot 已完成并在 epoch 10 early stop（best epoch 4，
full-val NLL=-2.0184、MSE=706.75、CSI16=0.7002）。正式 local Gaussian 训练仍待
完整数据，且该 staged pilot 的验证 NLL 后期退化，需要正式训练时调整协议。
本文件同时作为实现与验收记录。

## 相对 Stage A 的变化

- 把确定性 prior/posterior 的 mean network 扩展为 local diagonal Gaussian：
  - `p(z_t | s_{t-1}) = N(mu_p, diag(exp(logvar_p)))`
  - `q(z_t | s_{t-1}, e_t) = N(mu_q, diag(exp(logvar_q)))`
  - K=0，仍不引入 global factor `g_t`；
  - 采样使用 reparameterization；训练时 observation 步用 posterior sample，未来 12 步用 prior sample；
  - `logvar` 使用配置区间 clamp（初始候选 [-10, 5]）。
- ConvGRU、encoder、fusion 和 decoder 的共享结构不变；decoder 增加
  heteroscedastic VIL 的 `logvar_y` 分支，forecast loss 从 MSE+MAE 切换为 masked Gaussian NLL。
- 历史 VIL reconstruction 仍可配置打开/关闭；打开时同样用 Gaussian NLL。

## KL 定义与 reduction

diagonal Gaussian 的逐维 KL 使用解析式：

```text
KL(q||p) = sum_i [ log(sigma_p,i / sigma_q,i)
                   + (sigma_q,i^2 + (mu_q,i - mu_p,i)^2) / (2 sigma_p,i^2)
                   - 1/2 ]
```

- 模型同时返回/记录 `kl_local_sum`（latent 维度求和）和 `kl_local_per_dim`
  （除以 latent 维度数）。`kl_global = 0`（M3 没有 global factor），接口保留给 M4。
- 训练默认用 per-dim mean reduction（`kl_reduction: mean`）和 `kl_beta_max=0.1`。
  原因：初始化的 local Gaussian smoke 上，per-step KL sum 约为 3e5；sum reduction
  配 `beta_max=0.01` 在 optimizer step 2 出现 NaN gradient；改用 per-dim mean +
  beta 0.1 后训练稳定（per-dim KL 约 1，梯度有限）。`kl_reduction: sum` 仍保留在
  配置中，但若使用则 beta 需要降到约 1e-5 或更小，并重新做 warmup/beta 网格。
  所有日志同时记录 sum 和 per-dim，不能只打印 total。
- 支持 beta warmup 和 free nats；两者默认分别按 10–20 epoch / 关闭，记录每步 KL。
- M4 若要保持解析层级 KL，local conditional 的 `logvar` 不依赖 `g_t`（只让均值通过
  `B_t g_t` 依赖）。

## Loss

```text
L = L_forecast_NLL + beta * L_KL + lambda_recon * L_recon
```

- forecast NLL：mask 掉 VIL missing；每一帧先对 valid pixel 平均，再对 valid frame 平均；
- KL：按上面 reduction；不要只记录总 KL，分别记录 local/global（以及 per-dim 尺度）；
- reconstruction：对历史 13 帧 VIL 的 posterior 解码，权重 0.1 可关闭；
- Stage B 不改变数据、split、窗口与 encoder/decoder 输出分辨率。

## 从 Stage A 初始化

- 复用 encoder、fusion、ConvGRU 权重；
- 复用 decoder 的主干和 mean head，新增 logvar head 单独初始化；
- 复用 prior/posterior mean network 的主干与 mean 输出，新增 logvar head 单独初始化；
- 写一个显式的 `load_stage_a_weights` 映射并打印 missing/unexpected keys，不用盲目
  `strict=False` 静默跳过不匹配。
- 已实现：`load_stage_a_weights` 检查 unexpected keys 并返回新初始化 key；debug
  Stage A checkpoint 加载到 local model 后仅缺 6 个 logvar head keys；
  `scripts/train.py --init-from` 可在新 run 初始化共享权重。

## 必须补的测试

- q_params == p_params 时 KL 数值约为 0；随机参数 KL 非负、无 NaN/Inf；
- logvar clamp 生效；采样 seed 可复现；
- prior 只依赖 `s_{t-1}`、posterior 才依赖 `e_t`；未来 rollout 不调用 encoder；
- mask：修改 missing pixel 不改变 NLL/KL；
- 全模型 forward/backward 对各模块有非零梯度；
- 小批次 overfit 在 NLL+KL 下仍能降低 loss；
- KL/beta 的数值在可见日志里，不能只打印 total loss。

这些测试已实现并纳入 `pytest`（当前 77 个测试全部通过，含 M4 的 hierarchical
KL/模型测试）。

## M3 当前状态

已完成（2026-12-18）：

- local diagonal Gaussian prior/posterior、Gaussian decoder `logvar_y` head、analytic
  diagonal KL 和 masked Gaussian NLL；
- `LocalGaussianWorldModel`、builder、Stage A 共享权重加载、trainer 的 NLL+KL/
  warmup/free nats 支持与 `--init-from`；
- M3+M4 测试当前共 50 个通过；
- 合成数据 local Gaussian 1 epoch smoke（mean reduction，稳定）和真实 debug split
  1 epoch（partial VIL，从 Stage A 初始化）通过。
- real partial-VIL 16 windows、100 steps 的 NLL+KL overfit 通过（total loss
  明显下降，KL per-dim 1.38→0.05，forecast NLL 0.049→-1.178）。
- 2026-12-18 完成 20-epoch local Gaussian debug-split pilot（从 20-epoch
  Stage A debug checkpoint 初始化）：无发散，val NLL -0.387→-2.564，
  KL per-dim 1.408→0.067；debug split/partial VIL，非正式结果。由于初始化自
  Stage A 且目标函数不同，不能与 deterministic pilot 做受控优劣比较。
- 官方 2019-val Stage A best checkpoint 已就绪；Stage B local pilot 使用
  `configs/pilot_stage_b.yaml` + `--init-from outputs/stage-a-official-v1/best.pt`
  运行 debug job 1285，epoch 10 early stop（best epoch 4）；最佳 256-window val
  NLL=-2.1167，全 val NLL=-2.0184、MSE=706.75、CSI16=0.7002。

仍待完成：

- 已准备 `configs/pilot_stage_b.yaml`：staged 2018-train/2019-val local pilot,
  20 epochs、max_val_windows 256、early stopping 6；需用 `--init-from` 加载
  Stage A 共享权重。
- 真实 VIL 完整文件落盘后的正式检查；
- Stage A pilot 的 beta/epoch/validation 方案定稿（见 `EXPERIMENT_PLAN.md`）；
- 正式 local Gaussian 在 train/val 上的训练和评估；
- 概率评估（M5）和最终 beta/epoch 选择。
