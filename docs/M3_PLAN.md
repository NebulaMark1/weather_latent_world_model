# Milestone 3（Local Gaussian RSSM）设计草案

进入条件：Milestone 1 的真实 VIL 检查完成，Stage A 在真实 SEVIR 子集上完成小批次
overfit 和至少一轮 pilot。当前不要提前实现/训练本文件描述的模块。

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

- 按规划，`kl_local` 先在 latent 维度求和，再对 13 个 observation 步和 batch 求平均；
  `kl_global = 0`（M3 没有 global factor），但接口保留以便 M4。
- 296k 维局部 latent 的 KL 数值可能很大，不能直接照搬固定 beta。实现时同时记录
  `kl_local_sum` 和 `kl_local_per_dim = kl_local_sum / num_latent_dims`；配置中保留
  `kl_reduction: sum|mean` 以便比较，默认先按规划的 sum，并用短 pilot 做 beta 网格
  （例如 1e-4、1e-3、1e-2），观察 forecast NLL、KL 和 collapse 情况后再决定。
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

## 必须补的测试

- q_params == p_params 时 KL 数值约为 0；随机参数 KL 非负、无 NaN/Inf；
- logvar clamp 生效；采样 seed 可复现；
- prior 只依赖 `s_{t-1}`、posterior 才依赖 `e_t`；未来 rollout 不调用 encoder；
- mask：修改 missing pixel 不改变 NLL/KL；
- 全模型 forward/backward 对各模块有非零梯度；
- 小批次 overfit 在 NLL+KL 下仍能降低 loss；
- KL/beta 的数值在可见日志里，不能只打印 total loss。

## 进入 M3 前仍待完成

- 真实 VIL 文件落盘并验证 255 missing；
- 真实数据的小批次 overfit；
- Stage A pilot 的 beta/epoch/validation 方案定稿（见 `EXPERIMENT_PLAN.md`）。
