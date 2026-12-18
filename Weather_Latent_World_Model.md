现在可以把它推进到代码实现规格了。我想先做一个重要的架构收敛：**我们不再把 13 帧历史先压缩成一个 latent，再单独预测未来；而是把模型改成具有逐时刻 prior-posterior 更新的空间 RSSM（Recurrent State-Space Model）**。

这会让之前讨论的 Bayesian filtering 真正落到代码里：

- 每一帧新观测到来，posterior 更新当前状态；
- Dynamics 根据上一时刻状态预测当前 prior；
- 当前观测帮助修正 prior，形成 posterior；
- 13 帧观测结束后，不再接收观测，模型仅依靠 prior 和 Dynamics 向未来 rollout 12 步。

这样才有一个清晰的“观测—状态估计—状态演化—未来预测”闭环。

还有一个需要在代码里明确处理的数据细节：SEVIR 的 VIL 原始像素是 0–255 编码，其中 255 表示缺失值，不是极强回波；VIL 的编码是非线性的。官方资料也明确采用 13 帧历史预测后续 12 帧的设置。

[image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

SEVIR : A Storm+2

&#x20;因此数据预处理和 loss mask 必须从第一天就正确实现。



下面这份规划可以直接作为交给代码 Agent 的任务书。

# **SEVIR-HWLM 第一版代码实现规划**

架构已收敛

PyTorch

研究原型 v1.0

下面是一份可以直接复制给下游代码 Agent 的实现任务书。我把模型结构、数学定义、张量尺寸、数据处理、训练流程、评估方式、代码组织和验收标准都明确下来。

# SEVIR-HWLM：Uncertainty-aware Multimodal Latent World Model

## 0. 项目目标

实现一个基于 SEVIR 数据集的多模态强对流短临预测模型。

**任务：** 输入过去 65 分钟的 VIL、IR069、IR107 三种观测，预测未来 60 分钟的 VIL 雷达回波。

**核心研究问题：**

在多模态观测不完整、不同模态提供的信息不同的情况下，显式维护具有局部不确定性和全局相关不确定性的 latent weather state，是否能够改善未来雷达回波的概率预测质量？

**核心创新模块：Hierarchical Mist**

- Local Mist：表达每个空间位置、latent channel 的局部不确定性。
- Global Mist：通过低维共享随机因子表达跨空间位置的相关不确定性。
- Belief Dynamics：让局部和全局不确定性随 latent state 一起演化。

本项目第一版不实现完整的在线多模态 Observation Assimilation，不实现 Diffusion，不实现多峰 Gaussian Mixture。先完成 Gaussian hierarchical latent state-space model。

---

# 1. 固定实验设置

## 1.1 数据

使用 SEVIR。

输入模态：

- VIL：雷达垂直积分液态水含量。
- IR069：卫星红外水汽通道。
- IR107：卫星红外长波窗口通道。

预测目标：

- 未来 12 帧 VIL。

时间设置：

- 时间间隔：5 分钟。
- 历史输入：13 帧，共 65 分钟。
- 预测输出：12 帧，共 60 分钟。

输入原始形状：

- VIL: [B, 13, 1, 384, 384]
- IR069: [B, 13, 1, 192, 192]
- IR107: [B, 13, 1, 192, 192]

将两个 IR 通道 bilinear resize 到 384×384，得到统一的输入空间尺寸。

注意：resize 不代表增加了 IR 的真实空间分辨率。数据预处理必须保留其原始分辨率信息。

模型内部统一使用 PyTorch Conv3d 习惯的 [B,C,T,H,W]。

## 1.2 模型固定配置

```
model:
  latent_height: 48
  latent_width: 48
  latent_channels: 128
  global_factor_dim: 8

  input_frames: 13
  forecast_frames: 12

  encoder_type: causal_3d_cnn
  state_transition: conv_gru

  uncertainty_type: hierarchical_gaussian
  local_uncertainty: diagonal_gaussian
  global_uncertainty: low_rank_gaussian

  decoder_type: shared_2d_cnn
```

其他建议：

- Encoder 的三个模态分支结构相同，但参数独立。
- 不同模态先独立编码，再进行融合。
- 先不使用复杂 Transformer。
- 不使用 Encoder 到 Decoder 的高分辨率 skip connection，避免 Decoder 绕过 latent state。
- Decoder 在未来每一步共享参数。

---

# 2. 核心架构：Spatial RSSM

采用具有空间结构的 Recurrent State-Space Model。

模型需要同时维护：

1. Deterministic hidden state：s_t
2. Stochastic latent state：z_t
3. Global stochastic factor：g_t

其中：

- s_t：记录过去状态演化的确定性记忆。
- z_t：当前潜在天气状态。
- g_t：影响多个空间位置的共享随机因素。

状态更新过程：

```
previous state (s_{t-1}, z_{t-1})
              |
              v
       Prior Network
              |
              v
        p(g_t, z_t | past)
              |
              +----------------------+
              |                      |
              v                      v
       Current Observation      Prior Parameters
              |                      |
              v                      |
       3D Observation Encoder        |
              |                      |
              +----------+-----------+
                         |
                         v
                 Posterior Network
                         |
                         v
                  q(g_t, z_t | past, x_t)
                         |
                         v
                   Sample z_t
                         |
                         v
                 ConvGRU State Update
                         |
                         v
                   New state s_t
```

对于输入的 13 帧，执行 13 次 posterior update。

之后不再输入观测，利用 prior 进行 12 步未来 rollout。

## 2.1 Deterministic State

```
s_t: [B, 128, 48, 48]
z_t: [B, 128, 48, 48]
```

使用 ConvGRU：

```
s_t = ConvGRU(s_prev, z_t)
```

ConvGRU 采用标准 reset gate、update gate 和 candidate state。

建议使用 3×3 Conv2d 实现各个 gate。

---

# 3. 多模态 Observation Encoder

## 3.1 输入

三个模态分别输入独立的 Causal 3D CNN：

```
vil:   [B, 1, 13, 384, 384]
ir069: [B, 1, 13, 384, 384]
ir107: [B, 1, 13, 384, 384]
```

## 3.2 Encoder 结构

建议每个模态采用：

| Layer                   | Channels | Spatial size | Temporal size |
| ----------------------- | -------- | ------------ | ------------- |
| Input                   | 1        | 384          | 13            |
| Conv3D + stride (1,2,2) | 32       | 192          | 13            |
| Conv3D + stride (1,2,2) | 64       | 96           | 13            |
| Conv3D + stride (1,2,2) | 128      | 48           | 13            |
| Residual 3D Blocks      | 128      | 48           | 13            |

最终：

```
e_vil:   [B, 128, 13, 48, 48]
e_ir069: [B, 128, 13, 48, 48]
e_ir107: [B, 128, 13, 48, 48]
```

## 3.3 Causal Conv3D

必须实现 temporal causal padding。

时间维度不能使用对称 padding，否则第 t 帧的特征可能依赖未来帧。

对于 kernel temporal size = 3：

- 时间维度左侧 padding 2。
- 时间维度右侧 padding 0。
- 空间维度采用正常 padding。

所有时间卷积的 stride 为 1，保证输出仍有 13 个时间位置。

## 3.4 Multimodal Fusion

对每个时间位置 t：

```
e_t = Fusion(
    e_vil[:, :, t],
    e_ir069[:, :, t],
    e_ir107[:, :, t]
)
```

建议先使用轻量 gated fusion。

先分别通过 global average pooling 得到每个模态的全局特征：

```
v_m = GAP(e_m)
```

通过 MLP 得到三个 modality logits：

```
alpha = softmax(MLP(concat(v_vil, v_ir069, v_ir107)))
```

将权重广播到空间维度：

```
e_t = (
    alpha_vil * e_vil_t
    + alpha_ir069 * e_ir069_t
    + alpha_ir107 * e_ir107_t
)
```

最终：

```
e: [B, 128, 13, 48, 48]
```

注意：modality weight 只是融合权重，不等于 uncertainty。

---

# 4. Hierarchical Gaussian Latent State

这是最核心的模块。

不要直接使用一个完整的巨大协方差矩阵。

采用条件低秩 Gaussian：

```
g_t ~ Normal(mu_g, diag(var_g))

z_t | g_t ~ Normal(
    mu_local + B_local @ g_t,
    diag(var_local)
)
```

这里：

- g_t：8 维全局随机因子。
- mu_local：128×48×48 的局部均值。
- var_local：128×48×48 的局部对角方差。
- B_local：每个 latent channel、空间位置对全局因子的 loading。

数学表达：

[\
z_t=\mu_t^l+B_tg_t+\
\sigma_t^l\odot\epsilon_t^l\
]

[\
g_t=\mu_t^g+\sigma_t^g\odot\epsilon_t^g\
]

其中：

[\
\epsilon_t^g\sim N(0,I)\
]

[\
\epsilon_t^l\sim N(0,I)\
]

## 4.1 Global Factor

```
mu_g:     [B, 8]
logvar_g: [B, 8]
```

Global Factor Generator 使用：

```
input: concat(s_prev, pooled_observation_feature)
  |
  v
Global MLP
  |
  +--> mu_g
  |
  +--> logvar_g
```

Prior 只使用过去状态：

```
p_g = PriorGlobal(s_prev)
```

Posterior 使用当前观测：

```
q_g = PosteriorGlobal(s_prev, e_t)
```

## 4.2 Local Gaussian

```
mu_local:     [B, 128, 48, 48]
logvar_local: [B, 128, 48, 48]
```

Prior：

```
p_local = PriorLocal(s_prev, g_t)
```

Posterior：

```
q_local = PosteriorLocal(s_prev, e_t, g_t)
```

注意：这里的 local mean 和 variance 都依赖 global factor，因此 Local/Global uncertainty 并不是两套互不相关的变量。

## 4.3 Loading Generator

为了避免直接预测过于庞大的任意矩阵，采用小型 2D CNN：

```
B_loading = LoadingNet(s_t_or_feature)
```

输出：

```
[B, 128 * 8, 48, 48]
```

reshape 为：

```
[B, 128, 48, 48, 8]
```

然后：

```
global_effect = einsum(
    "bchwk,bk->bchw",
    B_loading,
    g_t
)
```

最终：

```
z_t = mu_local + global_effect + sigma_local * eps_local
```

Prior 和 Posterior 各有自己的 loading generator：

```
B_prior
B_posterior
```

为了控制计算量，可以让它们共享一个基础 loading backbone，再使用两个轻量 projection head；但第一版也可以直接独立实现。

---

# 5. Prior / Posterior 与 KL：必须正确实现

这是整个 Bayesian filtering 结构最重要的部分。

## 5.1 Prior

Prior 只看过去：

[\
p(g_t,z_t|s\_{t-1})\
]

具体分解：

p(g_t|s\_{t-1})\
p(z_t|g_t,s\_{t-1})\
]

## 5.2 Posterior

Posterior 看过去状态和当前观测：

[\
q(g_t,z_t|s\_{t-1},e_t)\
]

分解：

q(g_t|s\_{t-1},e_t)\
q(z_t|g_t,s\_{t-1},e_t)\
]

## 5.3 KL 分解

使用：

KL(q(g)||p(g))\
+\
E\_{q(g)}[KL(q(z|g)||p(z|g))]\
]

由于 local conditional distributions 都是 diagonal Gaussian，可以计算解析 KL。

对于两个对角 Gaussian：

[\
q=N(\mu_q,\sigma_q^2)\
]

[\
p=N(\mu_p,\sigma_p^2)\
]

其 KL：

[\
KL(q||p)=\
\sum_i\
\left[\
\log\frac{\sigma\_{p,i}}{\sigma\_{q,i}}\
+\
\frac{\sigma\_{q,i}^2+(\mu\_{q,i}-\mu\_{p,i})^2}\
{2\sigma\_{p,i}^2}\
-\frac12\
\right]\
]

Global KL 直接对 K=8 维计算。

Local KL 需要考虑两边 mean 都依赖 g：

[\
\mu_q(g)=\mu_q^l+B_qg\
]

[\
\mu_p(g)=\mu_p^l+B_pg\
]

令：

[\
\Delta\mu(g)=\
(\mu_q^l-\mu_p^l)+(B_q-B_p)g\
]

由于 q(g) 是 diagonal Gaussian，可以计算：

(\Delta\mu_0+\Delta B\mu_g^q)^2\
+\
\sum_k(\Delta B_k)^2\sigma\_{g,k}^{q,2}\
]

将该结果代入 diagonal Gaussian KL，即可得到解析的 local expected KL。

**不要直接构造 [B,N,N] 的完整协方差矩阵。**

其中 N=128×48×48，完整协方差在显存和计算上都不可接受。

KL 最终返回：

```
kl_global: scalar per sample
kl_local: scalar per sample
kl_total = kl_global + kl_local
```

实现时先对 latent 维度求和，再对 batch 求平均。

---

# 6. Belief Dynamics

对每个观测时间步：

```
p_t = prior(s_prev)

q_t = posterior(s_prev, e_t)

z_t = q_t.rsample()

s_t = ConvGRU(s_prev, z_t)
```

其中：

```
p_t:
    mu_g_prior
    logvar_g_prior
    mu_local_prior
    logvar_local_prior
    B_prior

q_t:
    mu_g_post
    logvar_g_post
    mu_local_post
    logvar_local_post
    B_post
```

Posterior 采样得到的 z_t 进入 ConvGRU。

## 6.1 未来 Rollout

13 帧观测结束后，保留最后的：

```
s_12
z_12
```

未来不再使用 observation encoder。

执行 12 次：

```
for k in range(12):
    p_next = prior(s_prev)

    g_next = sample_global(p_next)
    z_next = sample_local(p_next, g_next)

    s_next = ConvGRU(s_prev, z_next)

    y_next = Decoder(z_next)

    save(y_next)

    s_prev = s_next
```

注意：

- 未来使用 prior sample，不使用 posterior。
- 每一步共享 Prior、ConvGRU 和 Decoder 参数。
- 每一步的 global factor 和 local residual 都重新采样。
- 每一步 latent state 都依赖前一步 state。

---

# 7. Decoder

Decoder 将 latent state 解码成 VIL。

输入：

```
z: [B, 128, 48, 48]
```

输出：

```
vil_prediction: [B, 1, 384, 384]
```

建议：

| Stage             | Channels | Resolution |
| ----------------- | -------- | ---------- |
| Input             | 128      | 48         |
| Upsample + Conv2d | 128      | 96         |
| Upsample + Conv2d | 64       | 192        |
| Upsample + Conv2d | 32       | 384        |
| Output head       | 1        | 384        |

所有未来时间步共享 Decoder。

第一版不使用历史输入的高分辨率 skip connection。

## 7.1 概率输出

第一版采用 heteroscedastic Gaussian 输出：

```
mu_y:     [B, 1, 384, 384]
logvar_y: [B, 1, 384, 384]
```

计算 Gaussian NLL：

[\
L\_{NLL}=\
\frac12\
\left[\
\log\sigma_y^2+\
\frac{(y-\mu_y)^2}{\sigma_y^2}\
\right]\
]

对有效像素求平均。

注意：VIL 采用非线性编码，Gaussian NLL 是第一版的概率基线，不代表它是最终最适合 VIL 的分布。后续可以比较其他 likelihood。

确定性 baseline 可以使用相同 Decoder 的均值分支，训练 MSE/MAE。

---

# 8. 数据预处理

这是实现中必须重点检查的部分。

## 8.1 VIL

SEVIR 原始 VIL：

- 有效编码：0–254。
- 255：missing value。

建议第一版：

```
valid_mask = (vil != 255)

vil = vil.astype(float32)
vil = vil / 254.0

vil[~valid_mask] = 0.0
```

注意：missing value 不能被当作最大回波强度。

Loss 必须使用 valid_mask。

VIL 的原始编码是非线性的。第一版保留官方 encoded scale，便于复现已有 SEVIR 结果。

后续可增加解码到物理单位 kg/m² 的实验，但不要在第一版同时改变数据尺度和模型结构。

## 8.2 IR069 / IR107

- 保留原始有效值。
- 对每个模态使用训练集统计的 mean/std 标准化。
- 只使用训练集计算统计量。
- 缺失像素必须单独处理，不能参与 mean/std。
- 如果存在缺失，提供 validity mask 或使用一致的缺失填充值策略。

将 192×192 resize 到 384×384，使用 bilinear interpolation。

## 8.3 Dataset

每个样本：

```
{
    "vil_input": [13, 1, 384, 384],
    "ir069_input": [13, 1, 384, 384],
    "ir107_input": [13, 1, 384, 384],

    "vil_target": [12, 1, 384, 384],

    "input_mask": ...,
    "target_mask": ...,

    "event_id": ...,
    "start_time": ...
}
```

数据必须按 event ID 划分，不能先随机生成窗口再随机切分，否则同一事件的相邻窗口可能进入训练集和测试集。

建议采用时间切分：

- Train：2019-01-01 之前。
- Validation：2019-01-01 至 2019-05-31。
- Test：2019-06-01 及之后。

具体事件数量必须由 catalog 统计并记录。如果需要与官方基线严格对齐，再额外实现官方 train/test split。

每个 49 帧 event 可以生成多个 13+12 窗口，但所有窗口必须留在所属 event 的同一 split。

建议先生成 metadata index，不要一次性将完整数据集解压进内存。

---

# 9. Loss 设计

第一版使用以下目标：

[\
L=\
L\_{forecast}\
+\beta L\_{KL}\
+\lambda\_{recon}L\_{recon}\
]

## 9.1 Forecast Loss

对未来 12 帧：

\frac{1}{12}\
\sum\_{k=1}^{12}\
NLL(Y\_{t+k},\mu\_{t+k},\sigma\_{t+k})\
]

对 missing pixels 使用 mask。

每一帧先对有效像素求平均，再对时间维度求平均。

## 9.2 KL Loss

对 13 个 observation updates：

[\
L\_{KL}=\
\frac1{13}\
\sum\_{t=1}^{13}\
(KL_g^t+KL_l^t)\
]

使用 KL warmup：

- 初期 beta 从 0 逐渐增加。
- 可以设置 free-nats，防止 posterior 过早塌缩到 prior。
- 记录 KL global 与 KL local，不能只记录总 KL。

建议先试：

- beta_max = 0.01 或 0.1，具体取决于 KL 的 reduction 方式。
- warmup 前 10–20 epochs。
- free_nats 先做可配置参数，默认关闭，观察 KL 曲线后再启用。

不要直接照搬固定 beta，因为 latent 维度和 KL reduction 方式会显著影响数值。

## 9.3 Auxiliary Reconstruction

建议提供可选的历史 VIL reconstruction：

[\
L\_{recon}=\
NLL(VIL\_{input},Decoder(z\_{posterior}))\
]

第一版可先启用较小权重，例如：

```
lambda_recon: 0.1
```

只重建历史 VIL，不强制重建 IR069、IR107。

目的：帮助 latent state 保留当前雷达结构信息。

必须保留关闭该项的配置，以便做消融。

## 9.4 训练阶段

Stage A：确定性 baseline。

- Prior/posterior Gaussian 暂时关闭。
- 使用确定性 latent state 和 ConvGRU。
- 训练多模态预测网络。
- Loss：MSE + MAE。
- 保存 best checkpoint。

Stage B：Local Gaussian RSSM。

- 启用 global factor 之前，先将 K=0。
- 加入 local posterior/prior。
- 启用 KL。
- 训练 latent state-space model。

Stage C：Hierarchical Gaussian RSSM。

- K=8。
- 加入 global posterior/prior。
- 加入 local loading。
- 使用完整 hierarchical KL。
- 对比 Local-only 与 Local+Global。

Stage D：概率联合预测评估。

- 多次采样未来轨迹。
- 评估 CRPS、NLL、Variogram Score。
- 评估不同预测时效和不同回波强度。

Stage B/C 可以从 Stage A checkpoint 初始化 Encoder、Fusion、ConvGRU 和 Decoder；新增加的概率分支单独初始化。

---

# 10. 训练配置

建议默认配置：

```
training:
  optimizer: AdamW
  learning_rate: 0.0001
  weight_decay: 0.00001
  batch_size: 4
  epochs: 80

  scheduler: cosine
  warmup_epochs: 5
  gradient_clip: 1.0

  amp: true
  num_workers: 4

  kl_warmup_epochs: 15
  lambda_recon: 0.1

  train_mc_samples: 1
  val_mc_samples: 20

  early_stopping_patience: 12
```

Batch size 根据 GPU 显存调整。

优先保证 384×384 正式分辨率的可运行性。如果显存不够，可以先使用 gradient accumulation，而不是直接改变正式评估分辨率。

建议先使用 AMP 和 gradient clipping。

---

# 11. 评估指标

必须同时评估确定性与概率预测。

## 11.1 Deterministic Metrics

- MSE
- MAE
- CSI
- POD
- SUCR
- BIAS

CSI/POD/SUCR 使用 SEVIR 常用阈值：

```
thresholds = [16, 74, 133, 160, 181, 219]
```

注意：这些阈值对应原始 VIL encoded scale，不能直接应用在归一化到 [0,1] 的数据上。评估时先还原到原始 encoded scale。

按预测时效分别汇报：

- 5 min
- 15 min
- 30 min
- 45 min
- 60 min

## 11.2 Probabilistic Metrics

- Gaussian NLL
- CRPS
- Coverage / Reliability
- Variogram Score
- Energy Score（可选）

Validation 和 Test 时使用多个 posterior-independent prior rollout samples。

建议先用 20 个 samples，资源允许时增加。

CRPS 应基于预测样本或解析 Gaussian 计算。

Variogram Score 使用从完整 latent joint distribution 采样得到的未来 VIL 场。

空间位置对可以采样：

- 邻近位置；
- 一定距离的中距离位置；
- 少量远距离位置。

避免计算全图所有位置对。

## 11.3 Uncertainty Diagnostics

必须保存和可视化：

- Local variance maps。
- Global factor variance。
- Loading maps。
- Global covariance contribution。
- 不同预测时效下的预测方差。
- 预测误差与预测不确定性的关系。

至少检查：

1. global factor variance 是否塌缩。
2. loading 是否接近零。
3. Global Mist 是否只是在放大方差。
4. 高不确定性位置是否确实更容易出现预测误差。

---

# 12. 必须实现的消融实验

| Model | Multimodal | Local Gaussian | Global Gaussian |
| ----- | ---------- | -------------- | --------------- |
| A     | Yes        | No             | No              |
| B     | Yes        | Yes            | No              |
| C     | Yes        | Yes            | Yes             |

额外建议：

- VIL-only RSSM。
- Multimodal deterministic RSSM。
- Multimodal + Local Mist。
- Multimodal + Local + Global Mist。

所有对比尽量使用相同 Encoder、Fusion、Dynamics 和 Decoder 规模。

后续再增加：

- Global factor dimension K=4/8/16。
- 去掉 auxiliary reconstruction。
- 去掉 global loading。
- 不同预测时效。
- 模态缺失测试。

---

# 13. 代码项目结构

建议使用如下目录：

```
sevir_hwlm/
│
├── configs/
│   ├── base.yaml
│   ├── deterministic.yaml
│   ├── local_rssm.yaml
│   └── hierarchical_rssm.yaml
│
├── datasets/
│   ├── sevir_dataset.py
│   ├── preprocessing.py
│   ├── catalog.py
│   └── datamodule.py
│
├── models/
│   ├── encoder.py
│   ├── fusion.py
│   ├── conv_gru.py
│   ├── gaussian.py
│   ├── hierarchical_mist.py
│   ├── rssm.py
│   ├── dynamics.py
│   ├── decoder.py
│   └── world_model.py
│
├── losses/
│   ├── gaussian_nll.py
│   ├── kl_loss.py
│   ├── reconstruction.py
│   └── variogram.py
│
├── metrics/
│   ├── deterministic.py
│   ├── probabilistic.py
│   └── uncertainty.py
│
├── trainers/
│   ├── trainer.py
│   └── evaluator.py
│
├── scripts/
│   ├── inspect_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── run_ablation.py
│
├── tests/
│   ├── test_shapes.py
│   ├── test_kl.py
│   ├── test_mask.py
│   └── test_rollout.py
│
└── README.md
```

---

# 14. 关键模块接口

建议代码 Agent 按以下接口组织。

## ObservationEncoder

```
class ObservationEncoder(nn.Module):
    def forward(
        self,
        vil,
        ir069,
        ir107
    ):
        """
        Inputs:
            [B, 1, 13, 384, 384] for each modality

        Returns:
            e: [B, 128, 13, 48, 48]
        """
```

## HierarchicalMist

```
class HierarchicalMist(nn.Module):
    def prior(self, s_prev):
        """
        Return prior parameters:
            global mean/logvar
            local mean/logvar
            loading
        """

    def posterior(self, s_prev, e_t):
        """
        Return posterior parameters:
            global mean/logvar
            local mean/logvar
            loading
        """

    def sample(self, params):
        """
        Return:
            g: [B, 8]
            z: [B, 128, 48, 48]
        """

    def kl_divergence(self, q_params, p_params):
        """
        Return:
            kl_global
            kl_local
            kl_total
        """
```

## SpatialRSSM

```
class SpatialRSSM(nn.Module):
    def observe_step(
        self,
        s_prev,
        e_t
    ):
        """
        1. Compute prior.
        2. Compute posterior.
        3. Sample posterior z.
        4. Compute KL.
        5. Update deterministic state using ConvGRU.

        Return:
            s_t, z_t, q_params, p_params, kl
        """

    def imagine_step(
        self,
        s_prev
    ):
        """
        1. Compute prior.
        2. Sample prior z.
        3. Update deterministic state.
        4. Return next latent state.
        """
```

## WorldModel

```
class WorldModel(nn.Module):
    def forward(
        self,
        vil,
        ir069,
        ir107,
        target=None
    ):
        """
        1. Encode 13 observed frames.
        2. Perform 13 posterior updates.
        3. Roll out 12 future prior steps.
        4. Decode future VIL distributions.

        Return a dictionary containing:
            pred_mean
            pred_logvar
            latent_states
            posterior_params
            prior_params
            kl_global
            kl_local
            optional reconstruction
        """
```

---

# 15. 数值稳定性和实现要求

必须实现以下保护：

1. logvar clamp，例如 [-10, 5]，作为初始数值保护范围。
2. 所有 variance 计算使用 exp(logvar) 并确保数值稳定。
3. Gaussian sample 使用 reparameterization trick。
4. KL 计算不能产生 NaN 或 Inf。
5. Missing pixel 不参与 loss。
6. 评估时不能使用 posterior 预测未来。
7. 未来 rollout 不能读取未来观测。
8. 所有随机采样支持 seed。
9. 保存完整 config 和数据 split metadata。
10. checkpoint 保存 optimizer、scheduler、epoch、best metric、config 和随机状态。

---

# 16. 必须通过的单元测试

在正式训练前先通过以下测试：

## Test A：Tensor Shapes

输入随机张量：

```
B = 2
T_in = 13
T_out = 12
H = W = 384
```

检查：

```
encoder_output == [2, 128, 13, 48, 48]

latent_state == [2, 128, 48, 48]

global_factor == [2, 8]

forecast_mean == [2, 12, 1, 384, 384]

forecast_logvar == [2, 12, 1, 384, 384]
```

## Test B：KL

构造相同的 prior/posterior 参数：

```
q_params == p_params
```

应满足：

```
KL approximately 0
```

随机测试时 KL 应为非负，且不出现 NaN。

## Test C：Mask

构造含有 VIL=255 的样本。

确认：

- missing pixel 不参与 loss；
- valid pixel 正常计算 loss；
- 将 missing pixel 替换为不同数值不改变 loss。

## Test D：Gradient

对完整模型做一次 forward/backward。

确认：

- Encoder 有梯度；
- Posterior 有梯度；
- Prior 有梯度；
- Global loading 有梯度；
- ConvGRU 有梯度；
- Decoder 有梯度。

## Test E：Rollout

确认未来 12 步：

- 不调用 observation encoder；
- 只使用 prior；
- 输出形状正确；
- 每步状态均依赖上一时刻状态。

## Test F：Overfit Small Batch

使用 8–16 个样本训练一个小规模过拟合实验。

模型应能明显降低训练损失。

如果无法过拟合，优先排查数据读取、mask、KL、decoder 和 rollout 的实现。

---

# 17. 开发执行顺序

代码 Agent 不要一次性写完整模型然后直接训练。

请按以下顺序交付：

### Milestone 1：数据管线

交付：

- SEVIR catalog 解析。
- event-level split。
- 13→12 window generation。
- VIL/IR preprocessing。
- 数据可视化。
- 数据 shape tests。

### Milestone 2：Deterministic Baseline

交付：

- 3D CNN encoders。
- Multimodal fusion。
- ConvGRU。
- VIL decoder。
- 确定性训练与评估脚本。

先跑通一个完整训练 epoch，并完成小批次 overfit。

### Milestone 3：Local Gaussian RSSM

交付：

- Prior network。
- Posterior network。
- Local Gaussian latent。
- Analytic diagonal KL。
- Prior rollout。

### Milestone 4：Hierarchical Gaussian RSSM

交付：

- Global factor generator。
- Local loading generator。
- Hierarchical sampling。
- Analytic hierarchical KL。
- Global uncertainty diagnostics。

### Milestone 5：完整实验

交付：

- 训练脚本。
- Validation/test 评估。
- 多样本预测。
- CSI/POD/SUCR。
- NLL/CRPS/Variogram Score。
- 消融实验配置。
- 预测和不确定性可视化。

每个 milestone 都必须有独立可运行的测试，不允许在前一阶段尚未跑通时堆叠下一阶段模块。

---

# 18. 最终验收标准

项目第一版完成后，至少应该有：

1. 一套可以重复运行的 SEVIR 数据管线。
2. 一个完整的确定性多模态预测 baseline。
3. 一个 Local Gaussian RSSM。
4. 一个 Local + Global Hierarchical Gaussian RSSM。
5. 一个真正进行 prior-based autoregressive rollout 的未来预测模型。
6. 一套确定性和概率预测评估指标。
7. 一套 Global Mist 诊断可视化。
8. 完整的 ablation 实验。
9. 可复现的训练配置、checkpoint 和日志。

最重要的研究验收问题：

- Multimodal baseline 是否超过 VIL-only baseline？
- Local Mist 是否改善概率预测？
- Global Mist 是否比 Local-only 更好地表达跨空间相关性？
- Belief Dynamics 是否改善不同预测时效的概率预测质量？
- 模型的不确定性是否与实际预测误差具有合理关联？

不要为了让模型显得复杂而预设这些问题的答案。即使最后只有 Local Mist 或 Global Mist 的某一个设计表现出稳定价值，也可以成为后续研究的可靠起点。

**第一版优先保证数学定义正确、代码能够稳定训练、实验对照公平。不要在此阶段加入 Diffusion、Transformer、在线 Assimilation 或复杂物理约束。**

## **交给代码 Agent 前，我再强调四个关键点**

这份规划里有四个地方尤其不能让 Agent 擅自简化：

1. **Prior 和 Posterior 的信息边界。** Prior 只能看过去状态，Posterior 才能看当前观测。未来 12 步只能走 prior，不能把未来 target 或未来观测传进状态更新。
2. **Global Mist 的联合分布。** 不是额外预测一个 global embedding，而是通过共享随机因子 \\(g_t\\) 和位置相关 loading \\(B_t\\)，让不同空间位置的 latent state 产生相关性。
3. **Hierarchical KL。** 不能把 Local KL 和 Global KL 随便相加。必须按照条件分布分解，计算 \\(KL(q(g)||p(g)) + E_q(g)[KL(q(z|g)||p(z|g))]\\)。
4. **VIL 缺失值。** 255 必须作为 mask，而不是作为强回波。否则训练出来的模型会产生非常严重的数据错误。

   [image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

   SEVIR : A Storm+1



## **我对实现顺序的一个补充建议**

尽管最终架构已经明确，我仍然建议代码 Agent 先完成 Milestone 1 和 Milestone 2，不要直接实现完整 Hierarchical RSSM。

尤其是先做一个非常小的实验：用 8–16 个 SEVIR 样本，检查确定性模型能否过拟合；然后再用相同数据检查 Local Gaussian 的 KL、采样和梯度。这样可以把数据问题、时序模型问题和概率建模问题分开排查。

**最终我们要得到的不只是一个能预测未来 VIL 的网络，而是一个能在历史观测中形成 belief、在没有新观测时持续演化 belief 的模型。** 这是这项工作的研究主线。
