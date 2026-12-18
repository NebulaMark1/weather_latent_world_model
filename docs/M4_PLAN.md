# Milestone 4（Hierarchical Gaussian RSSM）实现与验收记录

状态（2026-12-18）：global factor、loading generator、hierarchical sampling、
analytic hierarchical KL、trainer 和 evaluator 已实现；合成数据和真实
partial-VIL debug split 的 smoke 已通过。正式 M3/M4 结果仍等待完整数据和正式
split；本文件只是实现/管线验证。

## 架构

- Global prior：`GAP(s_prev) -> MLP -> (mu_g, logvar_g)`，K=8；
  global posterior：`GAP(s_prev), GAP(e_t) -> MLP`。logvar clamp [-10, 5]。
- Local base prior/posterior 沿用 M3 的 M3 local Gaussian network，产出
  `mu_local_base, logvar_local`。
- Loading prior：`LoadingPrior(s_prev) -> [B, C, H, W, K]`；posterior：
  `LoadingPosterior(concat(s_prev, e_t))`。两个 loading network 独立，最后一层
  小初始化。
- 配置 `model.use_global_loading: false` 可用于消融：loading 置零，global factor
  仍采样并参与 global KL，但不通过 loading 影响 local z。
- `scripts/uncertainty_diagnostics.py` 可从 local/hierarchical checkpoint 提取
  local/global variance、loading RMS、global covariance contribution 和 decoder
  variance，保存 summary JSON、maps NPZ 及若干 PNG；当前按一个 validation window
  做 case study。
- 观测步：

```text
g_t ~ q(g_t | s_{t-1}, e_t) (training) 或 mean (eval)
z_t | g_t ~ N(mu_local_base + B_q g_t, diag(var_local_base))
s_t = ConvGRU(s_{t-1}, z_t)
```

未来 12 步只使用 global/local prior 和 ConvGRU，不调用 encoder。global factor
同样用 reparameterization 采样；未来步不复用观测步的 g。

## 关于 local variance 与解析 KL

规划 4.2 节文字提到 local mean 和 variance 都依赖 g；但 5.3 节给出的解析
local expected KL 只对 mean 的 g 依赖积分，若 variance 也依赖 g 则该公式不再
成立，需要 Monte Carlo。当前实现选择：

- `local mean = mu_base + B g`；
- `local logvar` 只依赖 s_prev（或 s_prev,e_t），不依赖 g；
- 因此可以使用解析的 `E_{q(g)}[KL(q(z|g)||p(z|g))]`。

这是为了保持 M4 的 analytic hierarchical KL 而做的合理特化；如果以后要让
local variance 也依赖 g，需要换成 MC 估计并重新验收 KL 数值。

## KL 与训练

- Hierarchical KL 严格按条件分解：
  `KL(q(g)||p(g)) + E_{q(g)}[KL(q(z|g)||p(z|g))]`；
- global KL 对 K=8 维直接算；local expected KL 的期望平方差解析为
  `(Delta mu0 + Delta B mu_g^q)^2 + sum_k (Delta B_k)^2 var_g^q,k`；
- 每步同时返回/记录 raw `kl_global_per_step`、`kl_local_per_step`、
  `kl_total_per_step` 及 per-dim 版本；
- 训练 loss 使用 `kl_total_per_dim`（除以 D+K）并采用本项目的默认
  `kl_reduction: mean`、`kl_beta_max=0.1`、15 epoch warmup；
  global 和 local 先在 raw KL 中相加再归一化，避免把 K 维 global KL 单独放大；
- loss 仍为 forecast NLL + beta * KL + 0.1 * reconstruction NLL；模型选择使用
  validation forecast NLL。

## 初始化与评估

- `scripts/train.py --init-from` 可加载 Stage A 或 Local Gaussian checkpoint；
  encoder/fusion/ConvGRU/local prior/posterior/decoder 共享，global prior/posterior
  和 loading networks 新初始化。实测从 local debug checkpoint 初始化 hierarchical
  model 有 32 个新 key。
- `scripts/evaluate.py` 已支持 hierarchical checkpoint，报告 masked NLL、MSE/MAE、
  CSI/POD/SUCR/BIAS，以及 global/local/total KL 均值。

## 验证结果（2026-12-18）

- 当前 67 个 pytest 通过（M4 时为 50，后续加入 M5/诊断/Energy Score/缺失模态/验证协议测试）；包括 hierarchical
  KL 的 Monte Carlo/极限测试、global/local loading 全模块梯度、采样 seed、
  imagine 不调用 encoder、builder 与 Stage A checkpoint 加载。
- GPU 稳态 benchmark（随机输入，384×384，batch 4，AMP，含 reconstruction 和 KL）：
  batch 1 0.179 s/step / 6.40 GB；batch 2 0.243 s/step / 12.62 GB；
  batch 4 0.396 s/step / 24.95 GB。batch 4 在 RTX 5090 32 GB 上可运行。
- 合成数据 hierarchical 1 epoch smoke 完成，loss/梯度有限。
- 真实 partial-VIL debug split 1 epoch（从 local Gaussian debug checkpoint 初始化）：
  val forecast NLL=-0.8567，val MSE=0.01374，val MAE=0.10297，
  val KL total per-dim=0.2863；全部有限。evaluate.py 复算 NLL=-0.85670，
  global KL=0.1089，local KL per-dim=0.28647。
- 2026-12-18 后续 20-epoch hierarchical debug-split pilot（从 20-epoch local
  debug checkpoint 初始化）：val NLL=-3.0761（best epoch 19）、val MSE=0.00411、
  val MAE=0.03048；epoch 20 global KL=0.505、total per-dim=0.127。此 split 上
  数值优于 local（NLL=-2.5620、MSE=284.44），但 hierarchical 是从 local
  checkpoint 继续训练 20 epoch，累计训练量不同，因此不是受控 ablation，仍非
  正式结果。
- 该 hierarchical debug checkpoint 的第一个 val window 诊断：local posterior
  var mean=1.64，global posterior var mean=0.625，posterior loading RMS
  mean=0.0309，global covariance contribution mean=0.00568；global 分支在
  参数/KL 上活跃，但在这个 debug 模型上对边际方差的贡献很小。

## 仍待完成

- Global uncertainty diagnostics：loading maps、global covariance contribution、
  loading 是否塌缩、预测误差—不确定性关系；当前已返回 global factor 样本和
  prior/posterior global params；现已增加单窗口 case-study diagnostic 脚本，
  但完整 validation 集诊断、误差—不确定性关系仍待完成。
- Stage C staged pilot best（epoch 1）单窗口诊断：global prior var mean=1.0035、
  posterior var=0.9871、global KL per dim=0.0052、loading RMS=0.0423、global
  covariance contribution=0.0193（local posterior var=0.5585）——global factor
  几乎停在 prior，global 分支在该 staged pilot 中未充分学习。
- 正式 M3/M4 训练、beta/K/epoch 网格、正式 val/test 结果。
- 已准备 `configs/pilot_stage_c.yaml`：staged 2018-train/2019-val hierarchical
  pilot, 20 epochs、max_val_windows 256、early stopping 6；需用 `--init-from`
  加载 Stage B shared checkpoint。
- 2019 val block 已下载验收；Stage A official pilot 已完成（full-val MSE=507.09、
  CSI16=0.7472）；Stage B local pilot 已完成（early stop，best epoch 4，full-val
  NLL=-2.0184）；Stage C hierarchical pilot 已完成（early stop，best epoch 1，
  full-val NLL=-2.1037、MSE=535.56、CSI16=0.7069，global KL per dim=0.0052）。
