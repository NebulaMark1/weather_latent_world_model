# 数据与管线验证记录

## 2026-12-18：IR069 首批真实文件检查

文件：`ir069/2018/SEVIR_IR069_RANDOMEVENTS_2018_0101_0430.h5`

```text
root keys: ['id', 'ir069']
ir069 shape: (545, 192, 192, 49), dtype=int16, chunks=None, compression=None
catalog rows for this file: 545 (unique ids: 541)
catalog file_index = 0..544
HDF5 'id' dataset order == catalog id order
sampled 8 events: no missing; valid value range [-6408, -2243] (int16)
max |catalog pct_missing - measured pct_missing| = 0
```

另外抽查了 catalog 中 `pct_missing > 0` 的事件，例如
`R18041208257288`（`pct_missing=0.091037326`）在 HDF5 中按 int16 最小值统计的缺失比例为
`164444 / (192*192*49) = 0.091037326`，与 catalog 精确一致。

第一个时间块（2018-01-01..04-30 随机事件，537 个三模态事件）的 IR069 训练集统计已实际计算：
有效像素 966,984,278 个，物理单位 mean = -38.036 °C，std = 11.318 °C。

结论：IR 的 HDF5 布局、catalog `file_index` 索引、`id` 顺序及缺失值编码
（int16 最小值 -32768）均已通过真实数据验证。VIL（uint8、255 缺失）待 VIL
文件下载完成后用同一脚本验证。

验证命令：

```bash
~/venv/bin/python scripts/check_raw_file.py \
  /data4/liaozheyu/data/sevir/ir069/2018/SEVIR_IR069_RANDOMEVENTS_2018_0101_0430.h5 \
  --modality ir069 --events 8 \
  --catalog /data4/liaozheyu/data/sevir/CATALOG.csv
```

## 2026-12-18：IR107 首批真实文件检查

文件：`ir107/2018/SEVIR_IR107_RANDOMEVENTS_2018_0101_0430.h5`（约 2.0 GB）

```text
root keys: ['id', 'ir107']
ir107 shape: (553, 192, 192, 49), dtype=int16
catalog rows for this file: 553 (unique ids: 549)
catalog file_index = 0..552
HDF5 'id' dataset order == catalog id order
sampled 8 events: no missing; valid value range [-6323, 1673] (int16)
max |catalog pct_missing - measured pct_missing| = 0
```

对 dev 时间块（2018-01-01..04-30 随机事件，537 个三模态事件）计算了完整 IR 统计量：

```text
ir069: mean = -38.036 °C, std = 11.318 °C, valid_pixels = 966,984,278
ir107: mean = -20.191 °C, std = 23.161 °C, valid_pixels = 966,985,244
```

结果写入 `manifests/dev_2018_0101_0430/ir_stats.json`，供 Stage A 的真实数据 smoke/overfit 使用。

## 2026-12-18：SIGUSR1 与续训 dry run（合成数据）

在单个 Slurm allocation 中用合成数据跑 20 epoch：

- 第一次运行到 epoch 3/20 后向训练主进程发送 SIGUSR1；进程打印
  `SIGUSR1 received; saved checkpoint and exiting` 并以 `status=preempted` 退出；
- 以完全相同的命令、配置和输出目录重新启动，日志显示
  `resumed run ... at epoch 3 batch 0/3 global_step 9`，随后完成到 epoch 20；
- 最终 `metrics.jsonl` 有 20 行，模型/optimizer/scheduler/RNG 状态已加载并续跑。

这是恢复机制的 dry run；正式使用 `run --bg` 前仍需用真实 SEVIR 子集按管理员规则再验收一次。

## 2026-12-18：合成 pipeline smoke

- 384×384、batch 4、AMP 的 GPU shape test 通过（单卡 RTX 5090，峰值约 25.7 GB）。
- 合成 SEVIR-layout 数据上完整跑过 `train.py → evaluate.py`：3 个 optimizer
  step、checkpoint、`metrics.jsonl`、按 lead time 的 MSE/MAE 均已生成。
- 这些是管线验证，不是模型效果结论。

## 2026-12-18：VIL 真实文件（partial prefix）

完整 VIL 文件尚在下载。把已下载的前 1900 个 1 MB 分片拼成一个长度等于完整文件
（12,369,823,840 bytes）的 sparse 文件后，`h5py` 可以正常打开并读取前缀内事件：

```text
root keys: ['id', 'vil']
vil shape: (1712, 384, 384, 49), dtype=uint8, raw data offset=2048
valid value range: 0..254; missing = 255
4 个 pct_missing>0 事件的实测缺失比例与 catalog 最大差 8.3e-17
```

用真实 IR069/IR107 + 该 VIL 前缀构造了 84 个事件、252 个窗口的 partial manifest，
并通过 `SEVIRWindowDataset` 读取、Resize、mask 和 `inspect_data.py` 可视化验证。
该 partial 文件的 `id` dataset 在文件末尾、不在前缀内，但训练 dataset 不使用它。

## 2026-12-18：完整 VIL 文件检查

2018 Jan-Apr VIL 文件完整落盘（12,369,823,840 bytes，12.37 GB）并通过
`scripts/check_raw_file.py`：

- root keys `['id','vil']`，`vil` shape `(1712, 384, 384, 49)` uint8；chunks=None，
  无压缩；
- catalog 1712 行、1700 unique IDs；HDF5 `id` 顺序和 catalog `file_index` 一致；
- 抽查前 8 个 event：valid range 0..254，缺失计数 0；catalog 与 HDF5 的
  `pct_missing` 差值最大 0；
- 之前 partial prefix 已对含 missing 的事件验证 255 缺失约定；完整文件现在可用。

下载队列已切换到 2019 Jan-Jun val block（3 个文件，共约 16.3 GB），仍在下载；
2018 train block 之后还有其余 train/val/test 文件。

## 2026-12-18：真实数据小批次 overfit（Test F）

- 数据：真实 SEVIR 事件，partial VIL 前缀 + 完整 IR069/IR107；
- 16 个训练窗口、batch 4、100 个 optimizer step、AMP、reconstruction 权重 0.1；
- 总 loss 前 5 步平均 0.63599 → 后 5 步平均 0.05851；step 1 total=0.77277、
  forecast MSE=0.33171、MAE=0.40083、recon=0.40222；step 100 total=0.05445、
  forecast MSE=0.00712、MAE=0.04335、recon=0.03975。

指标保存在本地 `outputs/overfit-real-partial/overfit_metrics.json`（输出目录不纳入
Git）；通过规划中的 Test F，说明数据/mask/decoder/rollout 链路在真实数据上可以
过拟合。这是调试实验，不是模型泛化结果。

## 2026-12-18：真实数据 debug 训练 epoch

把上述 84 个事件按时间后 20 个事件划成 debug val（64 train / 192 窗口，20 val /
60 窗口）后，用 `scripts/train.py` 在真实 384×384 数据上完整跑了 1 个 epoch
（48 个 optimizer step，DataLoader workers=2），并用 `scripts/evaluate.py` 评估：

- train_total=0.1904；val_forecast_total=0.0934、val_mse=0.01138、val_mae=0.08201；
- evaluate.py 在 encoded VIL scale 上给出 pooled MSE=734.14、MAE=20.83，并完成
  CSI/POD/SUCR/BIAS 阈值指标计算。

这是一个 event-level 的 debug split（非正式 Val），只用于验证真实数据上的
训练→保存→评估闭环；不影响正式 split 的结论。

## 2026-12-18：Milestone 3 local Gaussian 组件与 smoke

- 新增 diagonal Gaussian KL/reparameterization、local Gaussian prior/posterior、
  decoder logvar head、masked Gaussian NLL、LocalGaussianWorldModel、Stage A 权重
  加载和 trainer 的 NLL+KL 支持；当前 41 个 pytest 全部通过（覆盖 KL≈0/非负、
  clamp、seed、mask、全模块梯度、imagine 不调用 encoder、trainer resume/local smoke
  和 Stage A init）。
- 合成数据 local Gaussian 1 epoch smoke（`outputs/local-smoke-v2`，3 steps）：
  per-dim KL 约 1.02，forecast NLL 从 step 1 的 0.19396 到 step 3 的 -0.04563，
  梯度有限。第一次用 `kl_reduction=sum` + `beta_max=0.01` 时 per-step KL 约 3e5，
  step 2 出现 NaN gradient；该失败 run 已删除。改为 per-dim mean reduction +
  beta 0.1 后稳定，因此默认配置采用 mean reduction；sum 仍可配置。
- Stage A debug checkpoint 加载到 local model：仅缺 6 个 logvar head keys
  （prior/posterior/decoder 各 mean/logvar 分支），其余共享权重全部加载。
- 真实 partial-VIL debug split 的 local Gaussian 1 epoch（从 Stage A debug checkpoint
  初始化，48 steps，batch 4）：KL per-dim 从 step 10 的 2.258 降到 step 40 的 0.898；
  val forecast NLL=-0.6721、val MSE=0.01450、val MAE=0.10077、val KL=0.38226；
  所有梯度/损失有限。这是 partial VIL + debug split 的 pipeline 验证，不是正式结果。

## 2026-12-18：local Gaussian evaluate.py

`scripts/evaluate.py` 已支持 local Gaussian checkpoint，并新增 masked Gaussian NLL
（normalized VIL scale）。在真实 partial-VIL debug split 的 local checkpoint 上
（60 val windows，AMP）输出：

- NLL overall = -0.67204；各 lead 大约 -0.6707 到 -0.6731；
- encoded scale MSE=936.02、MAE=25.60；与 trainer validation 的 NLL=-0.67206、
  MSE=0.01450（×254²≈935.5）、MAE=0.10077（×254≈25.60）一致；
- 记录里带 `model_type: local_gaussian`、`nll scale: normalized_vil`、
  `mc_samples: 1`。多轨迹 mixture/CRPS/variogram 评估仍属于 M5。

## 2026-12-18：真实数据 SIGUSR1 resume 验收

- 配置：deterministic Stage A，真实 partial-VIL debug split（64 train / 20 val events），
  5 epoch，batch 4，输出 `outputs/resume-real-v1`。
- 第一次 run 完成 epoch 1 后，在 epoch 2 的 batch 35/48（global_step 83）向训练主
  PID 发送 SIGUSR1；日志打印 `SIGUSR1 received; saved checkpoint and exiting`，
  `status=preempted`，`latest.pt` 已保存。
- 用同一条命令、同一输出目录和配置重新启动，完成到 epoch 5；最终
  `metrics.jsonl` 恰好 5 行（epoch 1–5，global_step 48..240），没有重复 epoch 1，
  最后一次 best val forecast_total=0.03986。这确认了真实数据上的 SIGUSR1→同命令
  续跑；该验收使用的是 partial-VIL debug split，最终正式 pilot 仍会按同样方式监控。

## 2026-12-18：local Gaussian NLL+KL 小批次 overfit

- 真实 partial-VIL manifest、16 windows、batch 4、100 steps、local_rssm 配置；
  KL 使用默认 per-dim mean reduction、beta=0.1；
- total loss 前 5 步平均 -0.18375，后 5 步平均 -1.26710；
- KL per-dim 从 step 1 的 1.37909 降到 step 100 的 0.04752；
- forecast NLL 从 0.04880 降到 -1.17761，forecast MSE 从 0.06523 降到 0.01372；
- 这通过 M3_PLAN 中的“小批次 overfit 在 NLL+KL 下仍能降低 loss”检查。负 NLL
  来自较小的预测方差，是正常的高斯似然数值；仍是调试结果，不是泛化结果。

## 2026-12-18：稳态 step benchmark

`scripts/benchmark_step.py` 使用随机输入、batch 4、384×384、AMP、3 步 warmup、
10 步计时（单卡 RTX 5090）：

- deterministic Stage A：0.282 s/step（min=max=0.282），peak_alloc 20.16 GB；
- local Gaussian：0.334 s/step（min=0.333，max=0.334），peak_alloc 22.87 GB；
- 作为对照，真实 partial 数据上的 deterministic overfit 100 steps 平均约
  0.48 s/step（含 DataLoader），local overfit 约 0.51 s/step。

因此先前一次性 shape test 的 2.6 s/step 不代表稳定吞吐，README/EXPERIMENT_PLAN/
DECISIONS 中的 3.4 h/epoch、11 天等排期估计已修正为约 22–38 min/epoch（train）。
全量数据真实 I/O 和 validation 成本仍需在完整 manifest 上实测。

## 2026-12-18：Milestone 4 hierarchical Gaussian 实现与 smoke

- 新增 global factor prior/posterior（GAP + MLP，K=8）、prior/posterior loading
  networks（`[B,C,H,W,K]`）、hierarchical model 和 analytic hierarchical KL；
  KL 分解和 local variance 特化见 `docs/M4_PLAN.md`。
- 测试增至 50 个且全部通过：hierarchical KL 与 Monte Carlo 一致、q=p 时 KL≈0、
  global/local loading 全模块梯度、采样 seed、imagine 不调用 encoder、
  builder 与 Stage A 初始化。
- hierarchical GPU benchmark（随机输入、384×384、AMP、含 KL/reconstruction）：
  B=1 0.179 s/step / 6.40 GB；B=2 0.243 s/step / 12.62 GB；B=4 0.396 s/step /
  24.95 GB；B=4 可运行。
- 合成数据 hierarchical 1 epoch smoke 完成（loss/梯度有限）；真实 partial-VIL
  debug split 1 epoch 从 local Gaussian debug checkpoint 初始化（32 个新 key）：
  val NLL=-0.8567、val MSE=0.01374、val MAE=0.10297、val KL total per-dim=0.2863。
- hierarchical evaluate.py 复算：NLL=-0.85670；global KL=0.1089、local KL
  per-dim=0.28647、global KL per-dim=0.01361。loading map/global covariance
  contribution 诊断尚未输出；这些仍是 debug 结果。

## 2026-12-18：概率指标与 MC evaluator

- 新增 `metrics/probabilistic.py`（Gaussian/ensemble CRPS、mixture Gaussian NLL、
  ensemble coverage membership、variogram score）和
  `scripts/evaluate_probabilistic.py`；当前 56 个 pytest 通过。
- 局部 Gaussian debug checkpoint，2 windows ×2 samples：
  mixture NLL=-0.6798、mean-component NLL=-0.6797、ensemble CRPS=0.2655、
  Gaussian-mean CRPS=0.1254、variogram(672 pairs, p=0.5)=295.7。
- hierarchical debug checkpoint，2 windows ×2 samples：mixture NLL=-0.8618、
  ensemble CRPS=0.2226、variogram=240.1；elapsed 约 3.0 s。
- 覆盖率在 2 个 MC samples 下没有统计意义（仅验证 pipeline），默认配置会用
  20 samples；完整 val/test 的 MC 评估、reliability curve、Energy Score、
  uncertainty diagnostics 和消融实验仍待完成。

## 2026-12-18：消融配置与 no-loading 分支

新增 VIL-only、K=4/16、no-reconstruction、no-global-loading 配置，并验证
`build_world_model` 能按预期构建模型（VIL-only encoder 只有一个 modality，K 和
loading flag 生效）。`use_global_loading: false` 分支的 loading 参数在反向传播中
不接收梯度。当前 57 个 pytest 全部通过；正式消融训练仍依赖完整数据。

## 2026-12-18：20-epoch debug-split schedule pilot

- 数据仍是真实 partial-VIL 的 debug split（64 train / 20 val events，192/60 窗口，
  非正式 split）；deterministic Stage A，batch 4，20 epoch，共 960 optimizer steps。
- 训练完整走过 5 epoch warmup + cosine 衰减，无 NaN/发散；best epoch=20，
  val forecast_total=0.03136、val MSE=0.00378、val MAE=0.02758（normalized VIL）。
- 本次前 5 个 epoch 的 validation 指标与之前 5-epoch resume run 完全一致
  （例如 val_total 0.09409→0.03986），验证了相同 seed/config 下数据顺序和验证的
  可复现性；epoch 5 的 LR 因总 epoch 不同而不同，validation 指标仍一致。
- evaluate.py 复算 encoded-scale 指标：MSE=243.95、MAE=7.006；threshold=16 的
  overall CSI=0.7166、POD=0.8336、SUCR=0.8361、BIAS=0.997。与 trainer val
  MSE=0.00378×254²≈243.9、MAE=0.02758×254≈7.005 一致。
- 这仍是 debug split/partial VIL 的稳定性验证，不是正式 Stage A pilot 结果。

## 2026-12-18：20-epoch Local Gaussian debug-split pilot

- 从上面的 20-epoch Stage A debug checkpoint 初始化 local Gaussian（仅 6 个
  logvar head 新初始化）；同一真实 partial-VIL debug split、batch 4、20 epoch、
  960 steps、KL warmup 15 epoch、cosine LR。
- 完整 20 epoch 无 NaN/发散；val NLL 从 epoch 1 的 -0.3866 降到 epoch 20 的
  -2.5639，val MSE 0.02126→0.00441，val MAE 0.11094→0.03255；KL per-dim
  从 1.408 降到 0.0672。best=epoch 20。
- evaluate.py 复算 encoded scale：MSE=284.44、MAE=8.272、NLL=-2.5620、
  KL per-dim=0.06727；threshold=16 的 overall CSI=0.6828、POD=0.8770、
  SUCR=0.7551、BIAS=1.161。
- 同一 debug split 上 deterministic 20-epoch pilot 的 MSE=243.95、MAE=7.006、
  threshold-16 CSI=0.7166；local Gaussian 在 NLL/概率稳定性上通过，但确定性
  指标在这个小 debug split 上略差。两者目标函数不同，且数据/样本量很小，不能
  作为正式模型比较结论；另外 local 是初始化自 Stage A checkpoint 后训练 20 epoch，
  因此累计训练量也不同，不是受控 ablation。

## 2026-12-18：20-epoch Hierarchical Gaussian debug-split pilot

- 从上面的 20-epoch local Gaussian debug checkpoint 初始化 hierarchical model
  （32 个 global/loading 新 key）；同一 partial-VIL debug split、batch 4、20 epoch、
  960 steps、KL warmup 15 epoch。
- 完整 20 epoch 无 NaN/发散；best=epoch 19，val NLL=-3.0761，val MSE=0.00411，
  val MAE=0.03048；epoch 20 的 val NLL=-3.0760，MSE=0.00411，MAE=0.03026。
  epoch 20 的 KL：total per-dim=0.1270、global KL=0.5053、local per-dim=0.1275。
- evaluate.py 复算：encoded MSE=264.85、MAE=7.738、NLL=-3.0752、global KL=0.5049、
  local KL per-dim=0.12739；threshold=16 的 overall CSI=0.6958、POD=0.8790、
  SUCR=0.7695、BIAS=1.142。
- 同一 debug split 上，local Gaussian 为 NLL=-2.5620、MSE=284.44；hierarchical
  在这个小 debug split 上 NLL/MSE/CSI 均优于 local，但仍差于 deterministic 的
  MSE=243.95/CSI=0.7166。global KL 从 0.054 增至 0.505，说明 global 分支在训练，
  但 loading map/global covariance 诊断尚未导出。注意 hierarchical 是从 local
  checkpoint 继续训练 20 epoch，累计训练量和初始化都不同，因此这不是受控
  ablation，也不能用于声称 hierarchical 优于 local；正式比较需按相同初始化/
  epoch 训练。以上均非正式结果。

## 2026-12-18：Uncertainty diagnostics 工具

- 新增 `sevir_hwlm/analysis/diagnostics.py`（variance、loading RMS、global
  covariance diagonal 等）和 `scripts/uncertainty_diagnostics.py`；对
  local/hierarchical checkpoint 的一个 validation window 计算并保存 summary JSON、
  maps NPZ 及 PNG：local/global variance、loading RMS、global covariance
  contribution、decoder variance。
- hierarchical 20-epoch debug checkpoint（第一个 val window）：
  local posterior variance mean=1.64，global posterior variance mean=0.625，
  posterior loading RMS mean=0.0309，global covariance contribution mean=0.00568；
  global 分支在参数/KL 日志中活跃，但在这个 debug 模型上对边际方差的贡献很小。
- local debug checkpoint 也能运行（无 global 图/字段）；当前 59 个 pytest 通过。
  该工具仍只做单窗口 case study，误差—不确定性关系、完整 validation 聚合和
  完整 loading-map 报告仍待完成。

## 2026-12-18：VIL-only deterministic 初步消融

- 同一真实 partial-VIL debug split（64 train / 20 val events）、相同 seed、
  epoch=20、batch=4、优化器/调度器；只把 input_modalities 从三模态改为 `[vil]`。
- multimodal deterministic：encoded MSE=243.95、MAE=7.006、threshold-16
  CSI=0.7166、POD=0.8336、SUCR=0.8361、BIAS=0.9970；
- VIL-only deterministic：MSE=246.78、MAE=7.055、CSI=0.7144、POD=0.8417、
  SUCR=0.8253、BIAS=1.0199；
- 差异很小，且 debug split 数据量小，不能据此判断 IR 模态价值。本结果验证了
  VIL-only 配置和数据/训练路径；正式消融仍待完整数据和正式 val/test。

## 2026-12-18：误差—不确定性分析

- `evaluate_probabilistic.py` 现在按 lead 计算预测 std（MC sample VIL fields 的
  std）与绝对误差的 Pearson 相关，并按不确定性 bin
  `[0,0.01,0.02,0.05,0.1,0.2,0.5,1.0]` 汇总平均绝对误差；新增
  `pearson_from_sums` 及其单测。
- hierarchical 20-epoch debug checkpoint、2 windows ×2 samples smoke：
  overall Pearson=0.476，per-lead 约 0.58（5min）到 0.41（60min）；
  mean absolute error 随不确定性 bin 大体上升（0.006→0.077→0.153 等，样本数
  少的最高 bin 不稳定）。这验证了误差—不确定性关系 pipeline；2 个 MC sample
  的结果不能作为正式结论。
- 当前 60 个 pytest 全部通过。

## 2026-12-18：正式 pilot 数据准备脚本

- 新增 `scripts/prepare_official_pilot_data.py`：调用 `make_subset_manifest.py`
  以 2018 Jan-Apr random train + 2019 Jan-Jun val block 为范围、要求三模态文件
  实际存在，并在 train/val 都非空时计算 train-only IR stats。
- 在 2019 val files 尚未齐时试跑：脚本选中 537 个 2018 train events、1611
  windows，val 为空，并按预期以非零状态退出；临时输出目录已清理。
- 等 2019 IR107/VIL 文件完成后重新执行该脚本即可生成正式 pilot manifest。

## 2026-12-18：per-lead predictive variance

- `evaluate_probabilistic.py` 现在输出每个 lead 的 `predictive_std` 和
  `predictive_variance`（MC sample VIL fields 的 population std/variance），
  可直接用于“不同预测时效下预测方差”的评估。
- local debug checkpoint、1 window ×1 MC sample、CPU smoke：predictive
  std=variance=0、error-uncertainty Pearson=None（单样本预期），mixture NLL
  和 ensemble CRPS 仍有限；代码编译和 60 个 pytest 通过。

## 2026-12-18：reliability curve 选项

- `evaluate_probabilistic.py` 新增 `--reliability`，计算 nominal coverage
  0.1..0.9 的 coverage/reliability 曲线。
- hierarchical 20-epoch debug checkpoint、2 windows ×2 samples smoke：
  nominal 0.1..0.9 对应 overall coverage 约 0.055、0.109、0.162、0.212、
  0.260、0.304、0.346、0.384、0.420；在这个 2-sample debug smoke 中明显
  欠覆盖。正式评估需用 MC=20 和正式模型重新测量。
- 当前 60 个 pytest 全部通过。

## 2026-12-18：Energy Score（p=2 历史实现，后被 p=1 修复取代）

- 新增 `energy_score_per_frame`（p=2；利用样本均值计算 pairwise term）和
  `evaluate_probabilistic.py` 输出：`energy_score.per_lead/overall`。
- energy score 使用完整 valid VIL 场作为向量、对 valid pixel 求
  `E||X-y||² - 0.5 E||X-X'||²`，是 spatial/multivariate 分数，不是每像素平均；
  当前 61 个 pytest 通过。
- local debug checkpoint 的 MC=1 CPU smoke 中得到 energy_score≈903.7，符合单
  样本下退化为 squared-error 之和的预期。

## 2026-12-18：evaluation summary 工具

- 新增 `scripts/summarize_evaluations.py`：汇总多个 deterministic/probabilistic
  eval JSON，输出 CSV/Markdown；字段包括 MSE/MAE、NLL、CRPS、Variogram、Energy
  Score、coverage、threshold CSI/POD/SUCR/BIAS 和 KL。
- 已用 debug pilots/ablations 的 eval JSON 生成 `outputs/eval_summary_debug.csv`
  和 `.md` 作为工具验证；正式结果表待正式 checkpoint。

## 2026-12-18：training curve 工具

- 新增 `scripts/plot_training_curves.py`：读取训练 `metrics.jsonl`，绘制
  forecast loss、MSE、MAE 和 KL 的 train/val 曲线。
- 已为 `debug-pilot20-v1`、`local-debug-pilot20-v1`、
  `hier-debug-pilot20-v1` 生成曲线 PNG 并检查代码可运行；当前 61 个 pytest
  通过。

## 2026-12-18：模态缺失评估入口

- 模型 fusion 支持可选 `modality_mask`（1=present）：缺失模态 feature 置零、
  gate 排除该模态并重归一化；`evaluate.py` 和 `evaluate_probabilistic.py`
  新增 `--drop-modalities`，在 normalized space 将缺失 input 置零并传入 mask；
  输出记录 `dropped_modalities` 与 `missing_modality_fill=zeros_normalized`。
- local debug checkpoint、1 window CPU smoke：IR107 missing 时两种 evaluator
  仍输出有限指标，MSE≈70.34（同一窗口完整输入 MSE≈70.19）；这是 pipeline
  验证，不是正式缺失模态结论。
- 当前 86 个 pytest 通过。

## 2026-12-18：内部 2018-val Stage A pilot 完成

- background job 1266 用内部 2018 train/val split（430/107 events、1290/321
  windows）完成 20 epochs，best epoch 20，训练耗时约 2373 s：
  - train forecast MSE=0.002610、MAE=0.022829、train_total=0.026590；
  - val forecast MSE=0.003809、MAE=0.028668、val_total=0.032477。
- 用 `evaluate.py` 在全部 321 个内部 val windows 上复算：
  encoded MSE=244.41、MAE=7.239、threshold-16 CSI=0.7539、POD=0.8552、
  SUCR=0.8642、BIAS=0.9896。
- 这是 2018 内部时间 val 的开发 pilot，不是正式 2019-val pilot。

## 2026-12-18：缺失模态完整内部 val 结果

- 在内部 Stage A 最终 checkpoint（best epoch 20）上，对 321 个内部 val windows
  评估；结果由 `--drop-modalities` 生成，缺失 input 置零并由 fusion mask 排除：

| 缺失模态 | encoded MSE | MAE | threshold-16 CSI | POD | SUCR |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 244.41 | 7.239 | 0.7539 | 0.8552 | 0.8642 |
| VIL | 1293.48 | 20.259 | 0.2837 | 0.3948 | 0.5022 |
| IR069 | 249.07 | 7.295 | 0.7526 | 0.8504 | 0.8674 |
| IR107 | 250.23 | 7.392 | 0.7488 | 0.8561 | 0.8566 |

- VIL input 缺失时明显退化；IR input 缺失在这个内部 val 上影响较小。
- 此前基于 epoch 4 的 4-window CPU smoke 已被本结果取代。
- 第一次 GPU AMP 评测暴露 fusion mask 的 `-1e9` fill 在 fp16 下溢出；已改为
  `torch.finfo(logits.dtype).min`，并加入 AMP 兼容性单测；当前 86 个 pytest 通过。

## 2026-12-18：2019 val IR107 文件检查

- 2019 Jan-Jun val block 的 IR107 文件完成（2,630,036,592 bytes）并通过
  `check_raw_file.py`：
  - shape `(728, 192, 192, 49)` int16；
  - 728 行 catalog、id 顺序和 file_index 一致；
  - 抽查 8 个事件，missing=0，数值范围约 -84.68..46.63 °C；
- 2019 VIL 文件（6.15 GB）已开始下载；正式 pilot manifest 仍需该文件。

## 2026-12-18：2019 val 数据完成与 official pilot 启动

- 2019 Jan-Jun VIL 文件已完成（形状 `(851, 384, 384, 49)` uint8）并通过
  `check_raw_file.py`：
  - 851 行 catalog、id 顺序和 file_index 一致；
  - 抽查 8 个事件 missing 率约 0.122，valid 值范围 0..254，catalog missing
    统计与实测一致；
- `scripts/prepare_official_pilot_data.py` 生成正式 staged manifest：
  - train 537 events / 1611 windows（2018 Jan-Apr random block）；
  - val 431 events / 1293 windows（2019 Jan-Jun storm block 的 val 部分）；
  - test 181 events / 543 windows（同一 block 的 test 部分，pilot 未使用）；
  - train-only IR stats：ir069 mean=-38.0361/std=11.3178，ir107
    mean=-20.1910/std=23.1612；
- 已提交 Stage A 正式 pilot：最初 background job **1275**，2h；因 background
  队列被长期占用，已取消排队中的 1275 并改为 debug job **1277**（1h30m），配置
  `configs/pilot_stage_a.yaml`，manifest
  `/data4/liaozheyu/data/sevir/manifests/dev_official_pilot`，日志
  `outputs/slurm/stage-a-official-debug.log`。
- 数据下载队列在原 2019
  val block 完成后，进入 2018 Jan-Jun storm train block 时遇到一次 transient
  `requests.head` ConnectionError 并退出。已确认无残留 downloader，随后用
  `download_all_v3.sh` 带 10 次重试、从该 block 重新启动 tmux
  `sevir-download`；日志 `download_all_resume.log`，当前下载
  IR069/IR107 各约 3.01 GB、VIL 5.73 GB。

## 2026-12-18：正式 Stage A pilot 完成

- debug job 1277 完成 20 epochs（best epoch 19）：
  - train forecast MSE=0.002537、MAE=0.022192、train_total=0.025248；
  - val forecast MSE=0.007536、MAE=0.037469、val_total=0.045005。
- `evaluate.py` 在全部 1293 个 2019 val windows 上复算：
  encoded MSE=507.09、MAE=9.808、threshold-16 CSI=0.7472、POD=0.8300、
  SUCR=0.8822、BIAS=0.9409。
- 这是 2018 random train / 2019 storm val 的 staged pilot；不是全量 19,038-window
  正式训练。
## 2026-12-18：正式 Stage B local pilot 完成，Stage C 启动

- Stage B local pilot（debug job 1285，从 Stage A best 初始化）：
  - 训练在 epoch 10 因 6 个 epoch 无改善而 early stop；best epoch 4；
  - best 256-window val NLL=-2.1167，val MSE=0.01056、MAE=0.05264；
  - 全 1293 val windows 复算：NLL=-2.0184、MSE=706.75、MAE=13.693、
    threshold-16 CSI=0.7002、POD=0.8788、SUCR=0.7750、BIAS=1.1340。
  - 这在 MSE/CSI 上差于 Stage A deterministic（507.09/0.7472）；但 Stage B
    从 A 初始化且目标函数不同，不能当作受控优劣比较；val NLL 在 epoch 4 后
    持续退化，正式 local 训练需要重新调整学习率/KL/正则策略。
- Stage C hierarchical pilot 已在 debug job **1290** 启动（2h），从 Stage B
  best 初始化（32 个新 key），日志 `outputs/slurm/stage-c-official-debug.log`。

## 2026-12-18：正式 Stage C hierarchical pilot 完成

- Stage C（debug job 1290）从 Stage B best 初始化，在 epoch 7 因 6 个 epoch
  无改善而 early stop；best epoch 1；
  - best 256-window val NLL=-2.2335，val MSE=0.00803、MAE=0.04479；
  - 全 1293 val windows 复算：NLL=-2.1037、MSE=535.56、MAE=11.578、
    threshold-16 CSI=0.7069、POD=0.8943、SUCR=0.7714、BIAS=1.1594；
  - global KL per dim=0.0052、local KL per dim=0.7233、total=0.7233。
- Stage C 的 NLL/MSE 好于 Stage B（NLL=-2.0184、MSE=706.75），但仍差于
  Stage A deterministic（MSE=507.09、CSI16=0.7472）；由于初始化方式和目标函数都
  不同，这不是受控 A/B/C 比较。
- 需要注意该 checkpoint 的 global KL 很小；global factor 是否塌缩、能否真正
  贡献方差，需要结合 diagnostics 和正式训练进一步检查。
- 对 Stage C best（epoch 1）做单窗口 uncertainty diagnostics：
  - global prior var mean=1.0035、global posterior var=0.9871、future global
    var=1.0041；
  - global KL per dim=0.0052、posterior loading RMS=0.0423、global covariance
    contribution mean=0.0193；
  - local posterior var mean=0.5585；
  即 global factor 几乎未从 prior 更新，global 分支贡献很小。由于该 checkpoint
  在 epoch 1 就被选为 best（后续验证 NLL 持续退化），这一结果也受到 early stop
  和初始化方式影响，需要正式训练与更充分的 KL/epoch 协议验证。

## 2026-12-18：Stage B/C 官方 staged val 32-window MC=20 评估（p=2 历史结果）

本节记录修复前的 p=2 Energy Score 结果；p=1 修复后的公平评估见文末
“Phase 1 指标与验证协议修复”。

- 同一官方 staged val 的 32-window 子集、MC=20、batch=2、AMP、reliability：

| 指标 | Stage B local | Stage C hierarchical |
| --- | ---: | ---: |
| mixture NLL | -2.3007 | -2.5627 |
| mean-component NLL | -2.2813 | -2.5366 |
| CRPS ensemble | 0.0448 | 0.0363 |
| CRPS Gaussian mean | 0.0430 | 0.0346 |
| coverage 0.5 / 0.9 | 0.6065 / 0.8647 | 0.6679 / 0.9046 |
| Variogram | 21.05 | 19.19 |
| Energy Score | 1682.69 | 1163.76 |
| error-uncertainty Pearson | 0.5585 | 0.5748 |

- Stage C 在该子集的概率指标上优于 Stage B，且 90% coverage 接近 nominal；
  子集只有 32 windows，不能当作正式全量结果。Stage B/C 的全局 deterministic
  MSE/CSI 仍差于 Stage A，且 A/B/C 初始化和目标函数不同。
- 历史备注：当时 local/hierarchical trainer 的 validation 每个 batch 采样一次，
  没有使用 `training.val_mc_samples=20`；后续已实现 MC validation 并固定
  validation seed。

## 2026-12-18：正式 staged VIL-only 消融完成

- debug job 1293 使用 `configs/pilot_vil_only_deterministic.yaml`，与 Stage A
  official pilot 相同的 2018-train/2019-val staged manifest、seed、20 epochs、
  256-window validation 和 early stopping；仅 input_modalities 改为 `[vil]`；
- best epoch 19；在全部 1293 val windows 上：
  - encoded MSE=505.03、MAE=9.883、threshold-16 CSI=0.7470、POD=0.8334、
    SUCR=0.8782、BIAS=0.9490；
  - 对比 Stage A multimodal：507.09、9.808、0.7472、0.8300、0.8822、0.9409；
- 两者几乎持平，VIL-only 的 MSE 略低但其他指标略差；在该 staged 数据上 IR
  模态没有表现出可辨识的增益。完整 train/test 仍待验证。

## 2026-12-18：正式 staged no-reconstruction 消融完成

- debug job 1295 使用 `configs/pilot_no_recon_deterministic.yaml`；与 Stage A
  相同的 staged manifest、seed、20 epochs、256-window validation 和 early stopping；
  关闭历史 reconstruction；
- best epoch 19；在全部 1293 val windows 上：
  encoded MSE=513.20、MAE=9.866、threshold-16 CSI=0.7458、POD=0.8287、
  SUCR=0.8818、BIAS=0.9398；
- 对比 Stage A：507.09、9.808、0.7472、0.8300、0.8822、0.9409；无
  reconstruction 略差，说明辅助历史 reconstruction 在该 staged 数据上有小幅
  一致帮助。
- 已提交 no-loading hierarchical staged ablation（debug job 1302，从 Stage B
  best 初始化，用于与 Stage C 比较）。

## 2026-12-18：no-loading hierarchical 消融完成

- debug job 1302 从 Stage B best 初始化，epoch 7 early stop（best epoch 1）；
- 在全部 1293 val windows 上：
  - NLL=-2.0905、MSE=553.76、MAE=11.608、threshold-16 CSI=0.7130、
    POD=0.8793、SUCR=0.7903、BIAS=1.1127；
  - global KL per dim=0.0056，local KL per dim=0.7194；
- 对比 Stage C（loading）：NLL=-2.1037、MSE=535.56、CSI16=0.7069、POD=0.8943、
  SUCR=0.7714、BIAS=1.1594；no-loading 的 NLL/MSE 略差，但 CSI16/SUCR/BIAS
  略好，结果混合。两个 checkpoint 都在 epoch 1 被选中，global KL 均约 0.005；
  需要完整数据和稳定训练协议才能判断 global loading 的作用。

## 2026-12-18：scale-up 1,254-event manifest 与 Stage A 启动

- 2018 Jan-Jun storm train block 完成后，当前可用 train 数据为
  1,254 events / 3,762 windows；构建 `dev_scale1254`：
  - train 1,254 events / 3,762 windows；
  - val 431 events / 1,293 windows（2019 storm block）；
  - test 181 events / 543 windows；
  - train-only IR stats：ir069 mean=-38.7969/std=12.8163，
    ir107 mean=-18.0843/std=27.5611。
- 已用 `configs/pilot_stage_a.yaml` 在 1,254-event manifest 上启动 debug job
  **1304**（2h）；日志 `outputs/slurm/stage-a-scale1254-debug.log`。

## 2026-12-18：Phase 1 指标与验证协议修复

- `.gitignore` 的 `data/` 改为 `/data/`，新增并跟踪 `sevir_hwlm/data/` 源代码；
  原始 SEVIR 数据仍不进入 git。
- Energy Score 改为默认 p=1 Euclidean distance（L2 norm 一次方），保留 mask，
  支持 `max_pixels` 降采样；p=2 保留作对照。新增测试覆盖“均值相同、联合分布
  不同”的 ensembles（p=1 不同、p=2 退化为 0）以及 mask/降采样。
- Trainer validation 已实现 `training.val_mc_samples`：
  - 每个 validation batch 做 S 条完整 stochastic rollout；
  - mixture mean = component mean 平均；
  - mixture NLL 用 logsumexp，prediction CRPS 用 S 个 decoder field samples；
  - 确定性 MSE/MAE 使用 mixture mean；
  - validation 使用固定 seed（默认 `seed + 100003`），结束后恢复训练 RNG；
  - 新增测试验证 2×rollout 混合均值/NLL、确定性指标和 RNG 隔离。
- 新增 `predictive_variance_decomposition`：`Var_s(component mean)` 为
  latent-induced，`mean_s(component variance)` 为 decoder conditional，
  total 为两者之和；MC evaluator 与 validation 都会记录。
- 现有 Stage B/C/C-no-loading checkpoint 是修复前按单样本 validation 训练和
  early-stop 的；没有重新训练，先用新指标做公平评估。
- 真实 local 模型 1-epoch MC validation smoke（`stage-b-valmc-smoke-v1`，
  val_mc_samples=20）：val mixture NLL=-1.6454、CRPS=0.0656、
  latent variance=7.0e-5、decoder variance=0.0253；验证了新 validation 路径
  在真实模型上可运行。
- 公平评估（seed=0、MC=20、p=1）：32 windows 已复现；128 windows 结果见
  `docs/RESULTS.md` 第 6 节。128-window 上 Stage C 的 NLL/CRPS/Energy/MSE
  优于 Stage B；C-no-loading 为混合结果，latent variance 远小于 decoder variance。
- 当前 86 个 pytest 通过。

## 2026-12-18：P0 多尺度诊断、干预与区域 Variogram 基础设施

- 模型 forward 增加独立 `sample_global` / `sample_local` 和 phase-specific
  `global_mean_history` / `global_mean_future`；sample=True 时无论是否使用采样都
  消耗相同随机数，保证不同干预模式的 RNG 对齐；`sample=False` 仍保持完全
  deterministic。
- Evaluator 增加 `--no-sample-global`、`--no-sample-local`、
  `--global-mean-history`、`--global-mean-future`，并记录 `sampling` 标志。
- 新增区域分解 helpers 和 evaluator `--regional-metrics`：
  - r×r 非重叠区域；full / valid_echo / strong_echo；
  - latent/decoder/total/latent_fraction、区域均值 MSE/MAE/CRPS/coverage/
    interval width、逐 lead 和 overall；
  - 输出 JSON；`scripts/summarize_regional.py` 生成 CSV 与曲线。
- Variogram 新增 dense near/medium/far bands、有效像素对归一化、无有效对帧排除；
  legacy 未归一化 `variogram` 字段保留。
- P0.1–P0.3 的 32/128-window MC=20 诊断已完成；128-window 结果、曲线和
  干预对比见 `docs/P0_RESULTS.md`。
- 当前 86 个 pytest 通过。

## 2026-12-19：P0.4 区域概率与空间相关性诊断

- 新增 analytic Gaussian-mixture 区域 NLL/CRPS/quantile/PIT，独立 region
  variance floor（1e-30，不复用 pixel decoder 的 [-10,5] clamp）。
- 新增 spread-skill、RMSE、mean bias、residual variance、sample variance、
  `mean(latent/total)` 与 `mean(latent)/mean(total)` 两种 latent fraction。
- 新增 C normal/global/local/all 干预的 analytic 结果；event-level paired
  bootstrap（5000 次）覆盖 C vs no-loading 及 C global/local/all vs normal。
- 新增 evaluation-only spatial ensemble-member shuffle control（3 个 seed），
  单像素 CRPS/mean 基本不变，regional CRPS/coverage/sample variance 改变。
- 新增历史观测定义的 `strong_echo_history` / `strong_echo_history_any`；
  原未来 target `strong_echo` 保留作诊断。
- 1,254-event scale-up Stage A 已在完整 1293-window val 复核：
  MSE=450.47、MAE=9.086、CSI16=0.7688。
- 完整结果见 `docs/P0_4_RESULTS.md`；当前 86 个 pytest 通过。

## 2026-12-19：P1/P1.5/P1.6 基础设施

- 新增 A2 deterministic-latent Gaussian-decoder model、analytic validation/eval、
  Stage A 初始化；A2 训练已启动。
- 新增 P1.5 `gaussian_mixture_crps_u_statistic`（S>=2、排除 diagonal、不过 clamp、
  非零 mean/variance 梯度）；现有评估用 Gaussian-mixture CRPS 保留。
- Trainer 支持 `train_mc_samples`、`lambda_region`、多尺度 differentiable
  regional CRPS；支持 A2 单 Gaussian 和 stochastic U-statistic/ordinary finite
  mixture 三种口径。
- 新增 A2 shared-noise sampler `--shared-noise-rho` 和解析
  `regional_shared_noise_variance`；rho 网格评估待 A2 checkpoint 完成后运行。
- 单元测试：A2 builder/forward/Stage A loading、U-statistic synthetic dispersion、
  regional U-loss gradient 到 latent/loading、trainer smoke；当前 86 个 pytest 通过。
- 训练队列：A2 original 运行中；C original、C + regional U-CRPS、
  C-no-loading original、C-no-loading + regional U-CRPS 已提交 background；
  B/finite-mixture/A2+regional 尚待提交。
