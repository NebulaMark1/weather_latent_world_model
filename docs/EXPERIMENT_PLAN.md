# 实验落地计划（草案）

本文件记录当前算力约束下的阶段性实验计划。它不是模型定义；模型与训练超参仍以
`Weather_Latent_World_Model.md` 为准，必要时再根据 pilot 结果调整。

## 当前约束

- 252 的 GPU 任务必须走 `run`；debug 每日额度 8 GPU·h，`run --bg` 不限额度但会被抢占，提交前必须完成一次 SIGUSR1→重启的恢复验收。
- 三模态原始数据约 215 GB，正在按 train → val → test 分阶段下载。
- 默认 Stage A 模型约 9.24M 参数。单卡 RTX 5090、384×384、AMP、包含历史重建，
  batch 4 峰值约 25.7 GB。单次 shape test 的 B=4 计时为 2.6 s/step，但后续预热后
  合成 benchmark 为 0.282 s/step（local Gaussian 0.334 s/step），真实 partial
  数据 overfit 约 0.48–0.51 s/step，
  trainer 日志约 0.3–0.46 s/step；hierarchical 模型 batch 4 的预热后 benchmark
  为 0.396 s/step、peak 24.95 GB。该单次 shape test 测量不代表稳定吞吐，不能用于排期。
- 完整 train split 有 19,038 个窗口：batch 4 下约 4,760 step/epoch，按实测
  0.28–0.48 s/step 约 22–38 min/epoch；完整 80 epoch 约 30–51 h train 时间，
  再加 validation。之前 11 天的估计已作废；全量数据 I/O 仍需实测，DDP 的必要性
  重新评估。

## 分阶段建议

1. **数据验收（Milestone 1 收尾）**
   - 已用真实 IR069 文件验证 HDF5 布局、catalog `file_index`/`id` 顺序和
     int16 缺失值；VIL 文件到达后验证 uint8/255 缺失。
   - 计算 dev 子集/训练集的 IR mean/std，做真实数据可视化和 mask 检查。
2. **真实小批次 overfit（Test F）**
   - 使用 `scripts/overfit_small_batch.py`，16 个窗口、batch 4、约 100 step，
     只看训练 loss 是否明显下降。成功后再进入正式训练。
3. **Stage A pilot**
   - 先用代表性子集 + 正确的时间 val split 做 20–30 epoch 的 pilot，确认：
     数据读取吞吐、训练稳定性、val 指标随 epoch 的变化、是否需要调整学习率/epoch。
   - 候选规模（待 val 数据可用后决定）：
     - 500 事件（约 1,500 窗口）：约 375 step/epoch、约 1.8–3.0 min/epoch（单卡）；
     - 1,254 事件（2018 年 1–6 月两个下载块，约 3,762 窗口）：约 941 step/epoch、约 4.4–7.5 min/epoch。
   - 已准备 `configs/pilot_stage_a.yaml`：20 epoch、`max_val_windows: 256`、
     `early_stopping_patience: 6`；数据为 2018 Jan-Apr random train block +
     2019 Jan-Jun storm val block（partial official val）。按 0.28–0.48 s/step 估算
     20 epoch 约 0.6–1.1 h 单卡（再加 validation）；等待 val block 落盘和 manifest
     后先做真实数据 SIGUSR1 恢复验收（已在真实 partial-VIL debug split 上完成一次），
     再决定是否使用 `run --bg`。
   - 数据准备脚本 `scripts/prepare_official_pilot_data.py`：用 `--include`
     限定 2018 Jan-Apr random train + 2019 Jan-Jun val block，要求三模态文件
     都存在，并计算 train-only IR stats；在 val files 未齐时会以错误退出。
   - pilot 通过后再决定完整训练：可以降低 epoch、保持 `run --bg` 单卡可恢复训练，
     或后续补 DDP 多卡支持来压缩 wall-clock。
4. **Stage B / Stage C**
   - 只有在 Stage A 数据/训练/评估闭环稳定后，才扩展 Local Gaussian 与
     Hierarchical Gaussian；两者从 Stage A 的 encoder/fusion/ConvGRU/decoder 初始化。

## 尚待确认

- 为尽早得到可用的 val，下载队列已调整为：2018 随机 Jan-Apr 块 → 2019
  Jan-Jun storm 块（431 个 val 事件）→ 2018 Jan-Jun storm 块 → 其余 train →
  其余 val/test。这个早期 val 子集偏 storm 事件，只用于管线、overfit 和 pilot
  早停；正式报告仍使用完整 val/test split。
- pilot 每次 validation 是否先用固定 val 子集（例如 256 个窗口）以节省时间；
  完整 val/test 只用于最终评估。该选择固定后记录在 runner 配置里。
- 是否值得实现 DDP 多卡；这属于基础设施，不是论文模型创新，但如果完整 pilot 需要数天，会直接影响迭代速度。
- reconstruction 分支在 Stage A 是否保留；规划中 Stage A 只写 MSE+MAE，而 9.3 节建议 reconstruction 权重 0.1 且可关闭。pilot 前需要固定一个默认并记录。

## 执行状态（2026-12-18）

- M1：真实 IR069/IR107/VIL 的布局、缺失值、catalog mapping、IR stats 和
  dataset 读取均已检查；VIL 的完整 12.37 GB 文件已落盘并通过完整文件检查
  （1712 events、id/catalog 一致、uint8/0..254/255 missing）。下载队列已切换到
  2019 Jan-Jun val/test block；IR069（729 events）、IR107（728 events）和
  VIL（851 events）文件均已完整下载并检查通过；正式 pilot manifest 已生成
  （train 537 / val 431 / test 181 events，3447 windows），train-only IR stats
  已计算。原下载队列在进入 2018 Jan-Jun storm train block 时遇到一次 transient
  ConnectionError 并退出；已用带重试的 `download_all_v3.sh` 从该 block 重启，
  当前下载 3 个文件共约 11.7 GB。2018 Jan-Jun storm train block 已完成；
  当前可用 train 达 1,254 events / 3,762 windows，已构建 scale-up manifest
  `dev_scale1254`（train 1,254 / val 431 / test 181 events，5,598 windows）并
  计算 train-only IR stats。
- M2：真实 16 窗口 overfit 和一轮真实 debug split 训练→评估已完成（partial VIL，
  debug split，非正式结果）；另跑完 20-epoch debug-split 调度 pilot（完整
  warmup+cosine、960 steps、无发散）。为利用等待时间，另建 2018 内部
  train/val split（430/107 events，
  train-only IR stats）并提交 background Stage A pilot（job 1266，2h），它不是
  正式 2019-val pilot。该内部 pilot 已完成 20 epochs（best epoch 20，
  val_total=0.03248、val MSE=0.00381、val MAE=0.02867）；随后在 321 个内部
  val windows 上评估得到 encoded MSE=244.41、MAE=7.239、CSI16=0.7539。
  Stage A 正式 2019-val pilot（2018 random train / 2019 storm val）已用 debug
  job 1277 完成 20 epochs，best epoch 19：val_total=0.045005、val MSE=0.007536、
  val MAE=0.037469；全部 1293 个 val windows 上复算 encoded MSE=507.09、
  MAE=9.808、CSI16=0.7472、POD=0.8300。Stage B local pilot 已完成（early stop，
  best epoch 4；full-val NLL=-2.0184）；Stage C hierarchical 也已完成（early stop，
  best epoch 1；full-val NLL=-2.1037）。
  Scale-up Stage A pilot（1,254-event manifest，debug job 1304）已完成 20 epochs：
  best epoch 15，trainer val_total=0.042037、val MSE=0.006862、val MAE=0.035175
  （537-event pilot 为 0.045005/0.007536/0.037469）；完整 1293-window val 复算
  MSE=450.47、MAE=9.086、CSI16=0.7688（537-event 为 507.09/9.808/0.7472）。
- 恢复验收：已在真实 partial-VIL debug split 上完成 SIGUSR1 中断→同命令续跑
  （5 epoch，metrics 无重复 epoch），满足后续 `run --bg` 的恢复前置检查；
  正式 pilot 仍会按同一命令/输出目录监控。
- M3：为利用下载等待时间，local Gaussian 组件、trainer 集成、Stage A 初始化、
  合成 smoke 和真实 partial-VIL debug split smoke 已实现并测试；这早于
  `M3_PLAN.md` 初稿约定的“官方 Stage A pilot”，但只做了 pipeline 验证，没有
  正式结果结论。local Gaussian 评估已接入 masked NLL；正式 local Gaussian
  训练、beta/epoch 定稿和概率评估仍待完成。另完成 20-epoch local Gaussian
  debug-split pilot（从 20-epoch Stage A debug checkpoint 初始化，960 steps，
  无发散，KL per-dim 1.408→0.067，val NLL -0.387→-2.564）。
  另外 staged Stage B local pilot 从 official Stage A 初始化后 epoch 10 early
  stop（best epoch 4；full-val NLL=-2.0184、MSE=706.75、CSI16=0.7002），
  val NLL 后期退化；这不是受控的 Stage A/B 优劣比较。
- M4：global factor、loading generator、analytic hierarchical KL、hierarchical
  trainer/evaluator 和初始化已实现；合成 smoke、真实 partial-VIL debug split
  smoke、hierarchical KL Monte Carlo 测试通过。GPU batch 4 0.396 s/step /
  24.95 GB；另完成 20-epoch hierarchical debug-split pilot（从 local debug
  checkpoint 初始化，global KL 活跃）及单窗口 uncertainty diagnostics 工具。
  完整 validation 诊断和正式 M3/M4 训练仍待完成。
  Stage C hierarchical pilot 从 Stage B best 初始化（32 个新 key），在 epoch 7
  early stop（best epoch 1；full-val NLL=-2.1037、MSE=535.56、CSI16=0.7069，
  global KL per dim=0.0052）。
- M5：Gaussian/ensemble CRPS、mixture Gaussian NLL、coverage、variogram 指标和
  MC evaluator 已实现；local/hierarchical debug checkpoint 的小规模 MC smoke 通过。
  官方 staged val 的 32/128-window 子集 MC=20 已跑通：Stage C 的 mixture NLL/CRPS/
  Energy Score 优于 Stage B；C-no-loading 为混合结果。32/128 window 对比使用
  相同 seed、MC=20 和 p=1 Energy Score；完整 val/test
  的 MC=20 评估、uncertainty diagnostics 完整版和消融正式训练仍待完成；
  VIL-only、K=4/16、no-reconstruction、no-loading 消融配置已准备；已完成
  VIL-only deterministic 的 debug 消融和 staged official 消融（Val MSE 505.03 vs
  Stage A 507.09，CSI16 0.7470 vs 0.7472，几乎持平），单窗口 diagnostics 脚本、reliability
  curve、误差—不确定性分析和 Energy Score 已实现；模态缺失评估支持
  `--drop-modalities`。staged no-reconstruction 消融（MSE 513.20 vs Stage A
  507.09）略差；no-loading hierarchical 消融结果混合（NLL/MSE 略差，threshold
  CSI/SUCR/BIAS 略好，两个 checkpoint 的 global KL 都约 0.005）。Energy Score
  已改为 p=1 并加入 latent/decoder variance decomposition；MC validation 使用
  `training.val_mc_samples`、固定 validation seed 并恢复训练 RNG。当前测试总数 86。

## 2026-12-18 讨论后的方向调整

后续方向见 `docs/NEXT_STAGE_PLAN.md`：完整观测 VIL 预测未能迫使模型使用 global
latent，下一步转为“部分观测下的多模态 VIL/IR 临近预报”作为主任务，保留
VIL 主输出，加入 radar spatial masking、temporal dropout、IR 互补观测和明确
validity mask；A2 与外部强 baseline 进入下一阶段比较。
