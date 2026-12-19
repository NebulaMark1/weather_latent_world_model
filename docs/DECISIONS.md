# 实现决策记录

本文件记录把 `Weather_Latent_World_Model.md` 落成代码时做的关键技术选择，便于后续实验一致性和论文写作。日期：2026-12-18。

## 1. 数据协议

- 三模态事件：要求 VIL、IR069、IR107 三个 modality 都存在；IR 数据从 2018-01-19 才开始，因此多模态实验从 2018 开始。
- 重复事件：同一 event id 在同一 modality 有重复 catalog 行时，整条 event 剔除（与官方 `SEVIRSequence` 一致）。当前 manifest 为 12,824 个事件。
- 时间切分：train < 2019-01-01，val 2019-01-01..2019-05-31，test ≥ 2019-06-01；按 event 起始时间，窗口不跨 split。保留 `--split-mode official`（2019-06-01 前 train，之后 test）用于对齐官方基线。
- 窗口：默认官方 3 个窗口，起点 0/12/24；配置可切换到全部 25 个窗口。当前窗口数 38,472。
- VIL：255 = missing，有效值 /254；缺失像素填 0 并进入 mask。
- IR：int16 最小值 -32768 = missing；有效值按官方 1e-2 因子转成 °C，再用训练集 valid pixels 的 mean/std 标准化。
- IR 输入按 bilinear 从 192×192 放大到 384×384，mask 用 nearest；原始分辨率信息保留在 manifest。
- 数据返回所有 validity mask，但 v1 encoder 使用 1 通道零填充输入（按规划）；额外 mask 输入通道留作消融。

## 2. Stage A 确定性模型

- 状态布局与规划一致：`s_t` 为 ConvGRU 确定性状态，`z_t` 为 128×48×48 latent。
- 为了让 13 帧之后的 12 步真正可 rollout，同时给 M3/M4 一个公平对照，Stage A 使用**确定性 prior/posterior mean network**：posterior 输入 `(s_{t-1}, e_t)`，prior 只输入 `s_{t-1}`；未来 12 步只用 prior 和 ConvGRU，不调用 observation encoder。
- Stage A 没有 KL；prior 由 12 步未来 forecast loss 训练，posterior 由 reconstruction 和 future forecast 共同训练。M3 将把这两个 mean network 扩展为带方差的 Gaussian prior/posterior。
- Observation encoder：三模态各自独立 causal 3D CNN，时间卷积左 pad 2、右 pad 0；每个时刻做 GAP 后经 MLP 得 modality weights，softmax 加权融合。可选 `modality_mask`（1=present）会把缺失模态 feature 置零、在 gate 中排除并重新归一化；默认全部 present。
- 因果性细节：3D encoder 里的 GroupNorm 必须按时间片独立归一化，否则一个普通 5D GroupNorm 会混入未来帧；代码中实现为 `PerTimeGroupNorm3d`。
- Decoder：只以 `z_t` 为输入、无历史高分辨率 skip、未来各步共享参数；通道/分辨率按规划（128@96 → 64@192 → 32@384 → 1@384）。目前输出均值，logvar head 留给 M3。
- Loss：forecast 使用 mask-aware MSE + MAE；历史 VIL reconstruction 使用相同确定性 loss、权重 0.1 且可关闭。归约方式是每帧先对 valid pixel 平均，再对 valid frame 平均。
- 训练在 normalized VIL scale（[0,1]）上算 loss；评估把预测乘回 254 后在 encoded scale 上报 MSE/MAE。

## 3. 训练、恢复与评估

- AdamW、lr 1e-4、weight decay 1e-5、5 epoch warmup + cosine、gradient clip 1.0、AMP fp16、batch 4。
- 训练数据顺序由 epoch-seeded permutation 产生，支持 mid-epoch resume；checkpoint 保存 model/optimizer/scheduler/scaler/RNG/epoch/batch/global step/best metric/config 以及 manifest 数据 hash，并原子写 `latest.pt`/`best.pt`。
- 自动 resume：同一输出目录、同一 config（含 CLI override）和同一数据 hash 才能加载；不一致直接报错，避免不同实验混用。
- SIGUSR1：handler 只设置标志，训练循环在安全点保存并退出；同一命令重新启动即可继续。`run --bg` 前仍需按管理员规则做一次完整恢复验收。
- 模型选择用 validation 的 masked forecast MSE+MAE（normalized scale）；最终评估脚本按 lead time 在 encoded scale 上汇报 pooled MSE/MAE。
- 384×384、单卡 RTX 5090（32 GB）：默认模型 9.24M 参数；batch 4 + AMP + reconstruction 峰值约 25.7 GB。首次一次性 shape test 的 B=4 计时为 2.6 s/step，但预热后的合成 benchmark 为 0.282 s/step（local Gaussian 0.334 s/step），真实 partial 数据 overfit 约 0.48–0.51 s/step，trainer 日志约 0.3–0.46 s/step；2.6 s 不是稳定吞吐。全量 train split 19,038 窗口、batch 4（4,760 step/epoch）按实测约 22–38 min/epoch，80 epoch 约 30–51 h train + validation；全量 I/O 仍需实测，之前基于 2.6 s 的 11 天估计已作废。

## 4. 待 M3/M4 决定的问题

- KL 的 reduction/normalization 与 β：M3 已定为 per-dim mean reduction + β_max 0.1，
  同时记录 sum/per-dim；原因见第 5 节。
- 为保持层级 KL 的解析式，local conditional 的 logvar 不应依赖 `g_t`；只让均值通过 `B_t g_t` 依赖。若想让 variance 也依赖 g，需要改成 MC 估计。
- Decoder 只吃 `z_t` 是当前的有意选择；以后可做 `(s_t, z_t)` 的消融。
- CSI/POD/SUCR/BIAS 阈值指标已提前在 `sevir_hwlm/metrics/thresholds.py` 实现并接入
  `scripts/evaluate.py`；CRPS、Variogram Score、uncertainty diagnostics 仍属于 M5，尚未实现。

## 5. Milestone 3（Local Gaussian RSSM）

- local prior/posterior 在 Stage A 的共享 ConvGRU 状态和网络结构上输出 mean + logvar；
  logvar clamp 到 [-10, 5]；decoder 增加 `logvar_y` head。Observation 13 步用 posterior
  采样，未来 12 步只用 prior 采样；KL 只对 observation 步计算，M3 无 global factor。
- KL 默认按 latent 维度求平均（per-dim mean）并配 `kl_beta_max=0.1`、15 epoch
  warmup、free nats 默认关闭；同时记录 `kl_local_sum`。初始化的 local Gaussian smoke
  中 per-step KL sum 约为 3e5；sum reduction + beta 0.01 在 step 2 产生 NaN gradient；
  per-dim mean + beta 0.1 稳定。`kl_reduction: sum` 保留用于消融，使用时 beta 需要
  约 1e-5 或更小。这一实现修正了 M3_PLAN 初稿中“默认按 sum”的预设，但 sum 和
  per-dim 两套数值都会记录。
- Stage B loss：forecast masked Gaussian NLL + beta * KL + 0.1 * history masked
  Gaussian NLL reconstruction。模型选择用 validation forecast NLL；validation
  已改为使用 `training.val_mc_samples` 条完整 stochastic rollout 的 mixture NLL、
  mixture mean 确定性指标和 ensemble CRPS，并固定 validation seed、恢复训练 RNG。
  已有 Stage B/C checkpoint 是在此修复前训练和 early-stop 的。
- Stage A 初始化：`load_stage_a_weights` 使用 `strict=False` 但显式检查 unexpected
  keys，并返回 new/missing keys；`scripts/train.py --init-from` 只复用 encoder/fusion/
  ConvGRU/prior/posterior mean 主干/decoder 主干和 mean head，6 个 logvar head keys
  重新初始化。debug Stage A checkpoint 已实测。
- 验证：当时 50 个 pytest（当前 77，见 docs/VALIDATION）；合成 local Gaussian smoke 和真实 partial-VIL debug split
  1 epoch（从 debug Stage A checkpoint 初始化）均通过。这些是 pipeline 验证，
  不是正式结果。

## 6. Milestone 4（Hierarchical Gaussian RSSM）

- Global prior：`GAP(s_prev) -> MLP`；global posterior：`concat(GAP(s_prev),
  GAP(e_t)) -> MLP`；输出 K=8 维 diagonal Gaussian 的 mean/logvar，logvar clamp
  [-10,5]。
- Local base prior/posterior 沿用 M3 网络；分别增加独立的 prior/posterior loading
  network，输入 s_prev（posterior 还输入 e_t），输出 `[B, C, H, W, K]`；loading
  最后一层小随机初始化。
- 观测步 local conditional mean = local base mean + B g；local logvar 不依赖 g。
  这是解析 hierarchical KL 的必要条件；规划 4.2 节提到 mean/variance 都依赖 g，
  但 5.3 节的解析公式只对 mean 的 g 依赖积分，因此当前实现采用这个特化。
- Hierarchical KL 严格按 `KL(q(g)||p(g)) + E_q(g)[KL(q(z|g)||p(z|g))]`：
  global KL 对 K=8 维直接算，local expected KL 用解析期望平方差；global 和 local
  的 raw sum 先相加，再除以 D+K 做 per-dim mean（beta=0.1、warmup=15）。不对
  global/local 分别归一化，避免把 8 维 global KL 不公平放大。
- 未来 12 步只用 global/local prior 和 ConvGRU；每个未来步重新采样 g 和 z。
- `scripts/train.py --init-from` 可加载 Stage A 或 Local Gaussian checkpoint；
  从 local debug checkpoint 初始化 hierarchical model 有 32 个新 key。
- 验证：当时 50 个 pytest（当前 77，见 docs/VALIDATION；含 hierarchical KL Monte Carlo、global/local loading 梯度、
  imagine 不调用 encoder、builder/初始化）；GPU batch 4 稳态 0.396 s/step、
  peak 24.95 GB；合成与真实 partial-VIL debug smoke 通过。
- 待完成：loading map/global covariance contribution 的完整诊断输出，以及正式
  M3/M4 训练和 beta/K 网格。

## 7. Milestone 5（概率评估）

- MC 评估使用 `mc_samples` 个完整随机 rollout；默认取 `evaluation.mc_samples=20`。
  每个 rollout 重新采样 observation posterior 和 future prior。
- 确定性 MSE/MAE/CSI/POD/SUCR/BIAS 在 predictive mixture 的均值上计算；阈值仍还原
  到 encoded VIL scale。
- NLL 主指标为 equal-weight Gaussian mixture 的精确 NLL（与项目 Gaussian NLL 一样
  省略 `0.5 log(2π)` 常数）；同时保存 mean-component Gaussian NLL 作为诊断量。
- CRPS 同时保存基于 sampled VIL fields 的 empirical ensemble CRPS 和 per-component
  解析 Gaussian CRPS 的平均；前者是 mixture 的 MC 估计，后者是诊断量。
- Coverage 使用 empirical central intervals（默认 0.5/0.9）；reliability curve 未完。
- Variogram Score 使用 Scheuerer & Hamill 的标准形式：`p=0.5`，比较
  `|y_i-y_j|^p` 与 `E|X_i-X_j|^p`，不取 p 次根；空间对同时覆盖相邻/中等/远距离
  并包含两个方向（384×384 当前 672 对）；missing pixel 使相关对失效。
- Energy Score 默认使用 p=1、valid VIL 场的
  `E||X-y|| - 0.5 E||X-X'||`（Euclidean L2 norm），保留 mask，并可通过
  `max_pixels` 降采样；p=2 仅保留用于对照，其样本估计退化为集合均值的平方误差。
  同时输出 predictive variance 的 latent-induced 与 decoder conditional 分解。
- 完整 uncertainty diagnostics 聚合和消融正式实验仍待完成。
