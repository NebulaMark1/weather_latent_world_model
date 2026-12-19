# P0–P5 上游审查计划（2026-12-18 采纳）

本文件记录上游对 `NEXT_STAGE_PLAN.md` 的审查决定与新增要求。总体方向已正式采用
**Partial-observation Multimodal VIL Nowcasting**；保留 48×48 latent、3D CNN、
ConvGRU、K=8 Hierarchical Gaussian；暂不增加 Diffusion、Transformer 或其他
大型 backbone。

## P0：现有 checkpoint 补充诊断（无需重新训练）

### 0.1 Multi-scale Predictive Variance Decomposition

- checkpoint：Stage B、Stage C、C-no-loading；MC=20、同一验证窗口/seed/评价条件。
- 空间尺度 `r = [1, 4, 8, 16, 32, 64]`。
- 对区域 R 计算：
  - `latent_variance_R = Var_s(mean_{i in R}(component_mean_s_i))`
  - `decoder_variance_R = mean_s(sum_{i in R}(component_variance_s_i) / N_R^2)`
  - `total_variance_R = latent_variance_R + decoder_variance_R`
  - `latent_fraction_R = latent_variance_R / total_variance_R`
  - 其中 `N_R` 是区域 R 内有效像素数量。
- 每个尺度还要输出区域均值 MSE/MAE、CRPS、coverage 0.5/0.9、predictive
  interval width，并分 lead、完整区域/有效回波区域/强回波区域统计。
- 输出 JSON、汇总表和随空间尺度变化的曲线。

### 0.2 Global Factor Intervention

- 模型支持独立控制 `sample_global`、`sample_local`；不能用当前 `sample=False`
  替代，因为它会同时关闭 local/global sampling。
- 支持 normal、global_mean_only、local_mean_only、all_mean；并支持分别干预
  historical posterior、future prior、both。
- 对比预测均值、方差、CRPS、Energy Score、Variogram 和 multi-scale variance
  decomposition；不同 intervention 尽量共享基础随机噪声。

### 0.3 区域概率指标

- Variogram Score 使用有效像素对权重归一化；没有有效像素对的区域不计入平均；
  提高有效对采样密度。
- 分别报告 near/medium/far 距离的 Variogram；保留原始 legacy 指标。

### 0.4 精确区域概率评估与空间相关性诊断

- 对每个区域 R 和 latent rollout s：
  - `mu_s_R = sum_i(mu_s_i) / N_R`；
  - `var_s_R = sum_i(exp(logvar_s_i)) / N_R^2`；
  - 区域预测分布为等权 Gaussian mixture `F_R(y) = mean_s NormalCDF(y; mu_s_R, var_s_R)`；
  - 用数值二分求解 mixture quantiles。
- 输出 analytic mixture coverage 0.5/0.9、interval width、analytic NLL、
  Gaussian mixture CRPS、PIT histogram；保留旧 empirical ensemble 指标。
- 区域方差可能远小于 exp(-10)，不得对聚合后的区域 logvar 复用像素 decoder 的
  [-10, 5] clamp；使用独立的数值稳定下限。增加 S=1 与解析 Gaussian 一致性、
  已知混合分布数值测试；A2/B/C/no-loading 正式比较统一 CRPS 口径。
- 新增 regional spread-skill diagnostics：RMSE、mean predictive variance、
  sqrt(mean predictive variance)、spread-skill ratio、mean bias、residual
  variance、latent variance、decoder variance、latent fraction；
  同时保存 `mean(latent/total)` 与 `mean(latent)/mean(total)` 两种统计量。
- 对 normal/global_mean/local_mean/all_mean 补充所有尺度的 regional CRPS/MSE/
  coverage/interval width/spread-skill，重点关注 global sampling 对 regional CRPS 的贡献。
- 增加 evaluation-only spatial dependence destruction control：在每个空间位置独立
  打乱 ensemble member 对应关系，保留每个像素的边缘分布，破坏空间相关性；
  验证单像素 CRPS/mean 不变，比较 regional CRPS/variance/coverage/Variogram；
  重复多个 permutation seed。明确该操作破坏所有输出空间依赖，不能单独归因于
  global latent。
- 统计协议：优先同一批 128 windows；保存关键差值的逐 event 结果，使用 paired
  event-level bootstrap 95% CI；补充历史观测定义的 strong_echo 区域，保留未来
  真值筛选的 strong_echo 作为诊断。
- 当前实现约定：`strong_echo` 仍为未来 target 阈值筛选的诊断；新增
  `strong_echo_history`（最后一个历史 VIL 帧超过阈值）和
  `strong_echo_history_any`（任意历史 VIL 帧超过阈值，且历史 mask 有效）。

## P1：A2 与训练稳定性

- 1,254-event Stage A checkpoint 已在完整 1293-window val 复核：
  MSE=450.47、MAE=9.086、CSI16=0.7688（537-event 为 507.09/9.808/0.7472）；
  后续 A2/B/C 可基于该更强 Stage A 初始化。

- A2：deterministic latent、deterministic prior/posterior、Gaussian decoder；
  无 latent sampling、无 latent KL；forecast/reconstruction 使用 Gaussian NLL。
- decoder 是否输出分布与 latent 是否随机解耦；A2 评估使用解析 Gaussian
  NLL/CRPS，ensemble 指标可从 decoder 采样，无需重复 deterministic backbone。
- 允许比较 learning_rate=3e-5 和 1e-4；记录 train/val forecast NLL、logvar
  mean/percentiles、clamp ratio、squared error/predicted variance、gradient norm、
  latent/decoder variance。
- pilot 可用固定 seed 的 MC=4 或 MC=8 validation；候选 checkpoint 和最终结果
  统一 MC=20 复核。正式比较尽量从同一 Stage A checkpoint 初始化，保持相同数据、
  预训练预算、微调预算和模型选择协议；旧的 A→B→C 链仅作探索。

## P1.5：Multi-scale Probabilistic Supervision

- 独立实验分支；先完成 P1 基础模型，再运行本实验。
- `L_total = L_original + lambda_region * L_region`，
  `L_region = sum_r w_r * CRPS(regional_predictive_distribution_r, regional_true_mean_r)`。
- 初始尺度 `r=[8,32,64]`；每条 latent rollout 先聚合再计算区域概率分布；
  优先复用 Gaussian mixture CRPS；先试 train MC=2，资源允许时 MC=4。
- 记录额外训练耗时和显存；梯度必须传到 latent mean/logvar 和 loading；
  通过梯度量级确定 lambda_region 起点；记录区域损失是否导致 decoder variance
  无差别增大。
- 最低对照：A2 original、A2+regional loss、C original、C+regional loss、
  C-no-loading+regional loss；算力允许时加 B+regional loss；保持训练 MC 数量匹配；
  另设相同 MC 数量但不加 regional loss 的对照。
- 评价重点：regional CRPS/coverage、pixel-level accuracy、normalized Variogram、
  global intervention 是否削弱区域概率优势、是否无差别扩大预测方差；
  不能只以 coverage 接近 90% 判定成功。

## P2：Partial Observation 数据和训练协议

- 主要 pilot 用 `dev_scale1254`；537-event 仅快速调试。
- 输入显式提供每个模态的 validity mask；保留 clean observation、original
  valid mask、artificial missing mask、observed mask、corrupted observation。
- 人工缺失只作用于历史输入；未来 target 和原始 target mask 不允许被破坏。
- 第一轮条件：
  - S0 完整观测；
  - S1 固定 96×96 空间块遮挡，跨历史时间保持；
  - S2 固定 192×192 空间块遮挡，跨历史时间保持；
  - T1 最后 3 帧 VIL 缺失；
  - T2 最后 6 帧 VIL 缺失；
  - ST 空间遮挡与时间缺失联合；
  - IR069/IR107 默认保持可用。
- 训练使用完整观测与随机缺失的混合分布；验证使用预生成、固定、可复现的 mask
  manifest。
- 增加 masked historical reconstruction loss，监督原始有效且被人工遮挡的位置；
  corrupted observation 不能直接作为 clean reconstruction target。
- 所有模态均缺失的时间步使用 prior-only fallback；注意 partial spatial missing
  与整帧 missing 的区别。
- 旧单通道 checkpoint 初始化双通道 encoder 时，卷积权重复制到数据通道，新增
  mask 通道权重初始化为零，并测试全有效 mask 条件下输出一致性。

## P3：Cross-region Observation Update

- 同一历史窗口选不重叠区域 A、B；构造 O0（A、B 都缺 VIL）与 O1（恢复 A，B 仍缺），
  其他观测和 target 保持一致。
- 比较 B 区域历史缺失重建、未来预测 MSE/MAE/CSI、CRPS/NLL、predictive/latent/
  decoder variance、coverage/interval width；计算
  `delta_error_B` 和 `delta_variance_B`。
- 按 A-B 距离、lead、天气强度统计；加入等面积随机区域恢复和无关观测负对照；
  比较 A2/B/C/C-no-loading。
- 重点回答：恢复 A 是否改善 B；C 是否有额外改善；改善是否被 Global Factor
  intervention 削弱；不确定性变化是否与误差改善匹配。不要强制每个样本的不确定性
  下降，用配对统计和概率评分判断。

## P4：Baseline 和统计协议

- 优先级：Persistence → A/A2 → B/C/C-no-loading → VIL-only 同缺失协议 →
  ConvLSTM/SimVP → Earthformer（正式研究阶段）。
- 暂缓 Future IR auxiliary prediction、真实降水标签、DGMR/NowcastNet。
- 同时报告 full-region、masked-region、observed-region、per-lead、不同 VIL
  threshold（尤其 133/160/181/219）。
- 评估保存 event_id、window_id、mask_id 和逐窗口指标；关键差值用 paired
  event-level bootstrap；模型选择与最终 test 严格分离。

## P5：研究决策

- A2 与 C 接近：继续检查 latent stochasticity 必要性。
- B 与 C-no-loading 明显优于 A2：local latent uncertainty 可能有价值。
- C 在 masked-region、cross-region update、multi-scale probability 上稳定优于 B
  和 C-no-loading，且 global intervention 削弱优势：支持 Hierarchical Global Mist。
- 若现有模型没有相关更新能力，下一阶段再考虑显式低秩协方差 Bayesian Update；
  当前不实现该新机制。

## 当前实现状态（2026-12-18）

- P0.1 区域分解/区域均值指标 helpers 已实现并有单测；MC evaluator 支持
  `--regional-metrics`，可输出 JSON；新增
  `scripts/summarize_regional.py` 生成汇总 CSV 和曲线。32/128-window MC=20
  诊断已完成，128-window 结果见 `P0_RESULTS.md`。
- P0.2 `sample_global`/`sample_local`/`global_mean_history`/`global_mean_future`
  模型参数和 evaluator 参数已实现；RNG 对齐测试通过。C/B/C-no-loading 干预模式
  已在 32/128 windows 上运行，结果见 `P0_RESULTS.md`。
- P0.3 dense near/medium/far Variogram、有效对归一化、无有效对帧排除和 legacy
  保留已实现；128-window 结果见 `P0_RESULTS.md`。
- P1–P5 尚未开始；A2、mask-aware 双通道 encoder、cross-region update 协议等
  仍待实现。

补充（2026-12-19）：P0.4 已完成 128-window 首轮实现与评估：

- analytic Gaussian-mixture regional metrics、spread-skill、两个 latent fraction
  统计量、PIT histogram 已实现；
- C/B/C-no-loading normal 与 C global/local/all 干预已跑 128 windows；
- 空间 ensemble-member shuffle control 已在 C normal 上跑 3 个 permutation seeds；
- event-level 逐 event 结果与 paired bootstrap 已对 C vs no-loading、C global/
  local/all vs normal 等关键差值运行；
- 历史观测 strong_echo 与历史 any strong_echo 类别已实现并纳入 regional 结果。

结果见 `P0_4_RESULTS.md`。P1、P1.5、P2–P5 尚未开始。研究主线见
`RESEARCH_VISION.md`。

2026-12-19 后续进展：P1 A2 模型/训练/validation 与 P1.5 U-statistic 区域
CRPS/训练集成已实现，首批训练配置已创建并开始排队；详见
`P1_P1_5_PLAN.md`。
2026-12-19 进一步进展：A2 训练和完整 val 评估已完成，见
`P1_RESULTS.md`。

## P0 实现定义（2026-12-18）

- 区域 R 采用非重叠的 r×r tile；r=[1,4,8,16,32,64]，384 可被整除。
- 类别：
  - `full`：所有 valid target 像素；
  - `valid_echo`：valid 且归一化 VIL > 0；
  - `strong_echo`：valid 且 raw VIL >= `--strong-threshold`（默认 133）。
  - 默认 `N_R` 为 tile 内属于该类别的有效像素数。
- 区域点预测指标使用 mixture mean；CRPS/coverage/interval width 使用
  decoder field samples 的区域均值；coverage 默认 0.5/0.9；逐 lead 和 overall
  均输出。
- Variogram normalized 使用 dense grid（默认每轴 16 个位置）分别计算
  near/medium/far band；每帧按有效像素对权重归一化；无有效对的帧不计入平均；
  原有未归一化结果保留在 `variogram` legacy 字段。
- Evaluator 输出包含 `sampling` 标志、`regional` 结果和
  `variogram_normalized`；`scripts/summarize_regional.py` 将多个 JSON 汇总为
  CSV 并绘制随 r 变化的方差/指标曲线。
