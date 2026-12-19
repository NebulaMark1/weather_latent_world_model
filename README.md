# SEVIR Hierarchical Latent World Model

Uncertainty-aware multimodal latent world model for radar nowcasting on SEVIR.

Task: given 13 frames (65 min) of VIL, IR069 and IR107 observations, predict the
next 12 frames (60 min) of VIL as a probability distribution.

The research question is whether an explicitly maintained latent weather state
with *local* (per-location diagonal) and *global* (shared low-rank stochastic
factor) uncertainty improves probabilistic nowcasting over deterministic and
local-only models.  The design follows
[Weather_Latent_World_Model.md](Weather_Latent_World_Model.md); that document is
the authoritative specification.  Implementation choices and measured compute
are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).
Real-data checks are recorded in [docs/VALIDATION.md](docs/VALIDATION.md).
The staged compute/experiment plan is in
[docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).

## Status

- **Milestone 1 (data pipeline)**: catalog parsing, event-level split, 13+12
  windows, VIL/IR preprocessing, masked targets, synthetic tests, and real-data
  checks (IR069/IR107/VIL layout, missing-value conventions, catalog mapping,
  IR statistics, visualization) are complete.  The full 2018 VIL file has now
  been downloaded and checked; the 2019 Jan-Jun IR069/IR107/VIL files are
  downloaded and checked; the official Stage A pilot manifest is built, and a
  1,254-event scale-up manifest (2018 random + 2018 Jan-Jun storm train) is ready.
- **Milestone 2 (deterministic baseline)**: model, masked losses, trainer with
  resumable checkpoints, and evaluation script are implemented.  A GPU
  feasibility test at 384x384, an end-to-end synthetic smoke run, a real
  16-window overfit test, and a one-epoch real-data debug training+eval run
  passed.  A 20-epoch real-data debug-split schedule pilot also completed;
  an internal 2018-val pilot completed, and the official Stage A pilot on the
  2018-train/2019-val staged split completed (debug job 1277; best epoch 19,
  val_total=0.04501, full-val MSE=507.09, CSI16=0.7472).  A scale-up Stage A
  pilot on the 1,254-event manifest completed (debug job 1304; best epoch 15,
  trainer val_total=0.04204, val MSE=0.006862, val MAE=0.035175; full-val
  evaluator MSE=450.47, MAE=9.086, CSI16=0.7688, versus 507.09/9.808/0.7472
  for the 537-event pilot).
- **Milestone 3 (Local Gaussian RSSM)**: local diagonal Gaussian prior/posterior
  and decoder logvar heads, analytic diagonal KL, masked Gaussian NLL, Stage A
  weight initialization, and trainer support are implemented.  CPU tests pass,
  and a synthetic smoke plus a real partial-VIL debug-split epoch passed.  A
  20-epoch local-Gaussian debug-split pilot from the 20-epoch Stage A debug
  checkpoint also completed.  The staged Stage B local pilot initialized from
  the official Stage A checkpoint early-stopped at epoch 10 (best epoch 4):
  val NLL=-2.1167, full-val MSE=706.75, CSI16=0.7002; it did not beat the
  deterministic Stage A pilot on these metrics, and the objectives differ.
  Formal local training remains pending the complete data.
- **Milestone 4 (Hierarchical Gaussian RSSM)**: K=8 global factor, global
  prior/posterior, prior/posterior loading networks, analytic hierarchical KL,
  trainer and evaluator support are implemented.  Synthetic and real
  partial-VIL debug smokes passed, and a 20-epoch hierarchical debug-split
  pilot initialized from the local debug checkpoint completed; uncertainty
  diagnostics for local/global variance, loading norms and global covariance
  contributions are available.  Formal training is pending the complete data.
  The staged Stage C hierarchical pilot early-stopped at epoch 7 (best epoch 1):
  full-val NLL=-2.1037, MSE=535.56, CSI16=0.7069, but global KL per dim is only
  0.0052 at that checkpoint.  It remains worse than Stage A deterministic on
  MSE/CSI and is not a controlled A/B/C comparison.
  See [docs/M4_PLAN.md](docs/M4_PLAN.md).
- **Milestone 5 (probabilistic evaluation and ablations)**: Gaussian mixture NLL,
  ensemble/Gaussian CRPS, coverage and variogram score utilities plus a Monte
  Carlo evaluator are implemented, and ablation configs are prepared.  Formal
  M3/M4/M5 training, full val/test evaluation and ablation runs remain pending.
  Fair MC=20 evaluations on 32- and 128-window official-staged-val subsets have
  been run for Stage B/C/C-no-loading with the fixed p=1 Energy Score and
  latent/decoder variance decomposition.  Stage C has better mixture NLL/CRPS/
  Energy than Stage B; no-loading is mixed; latent-induced variance is only
  ~2-4e-5 while decoder conditional variance is ~6e-3.
  Validation now implements `training.val_mc_samples` with fixed RNG isolation.
  See [docs/RESULTS.md](docs/RESULTS.md) for the consolidated numbers.
  A staged official VIL-only deterministic ablation is essentially tied with
  the multimodal Stage A on val (MSE 505.03 vs 507.09; CSI16 0.7470 vs 0.7472).
  A staged no-reconstruction ablation is slightly worse than Stage A on every
  val metric (MSE 513.20 vs 507.09; CSI16 0.7458 vs 0.7472).  The no-loading
  hierarchical ablation is mixed (NLL/MSE slightly worse, threshold CSI/SUCR/BIAS
  slightly better; both runs early-stopped with global KL near 0.005).
  A first uncertainty-diagnostics script and error-uncertainty analysis are also
  implemented.  See
  [docs/M5_PLAN.md](docs/M5_PLAN.md).

Consolidated current results and caveats: [docs/RESULTS.md](docs/RESULTS.md).
Next-stage research direction and open questions for upstream review:
[docs/NEXT_STAGE_PLAN.md](docs/NEXT_STAGE_PLAN.md).
Adopted P0–P5 implementation plan and current status:
[docs/P0_P5_PLAN.md](docs/P0_P5_PLAN.md).
P0 multi-scale/intervention/variogram results:
[docs/P0_RESULTS.md](docs/P0_RESULTS.md).
P0.4 analytic regional probability, spread-skill, shuffle-control and event-level
bootstrap results: [docs/P0_4_RESULTS.md](docs/P0_4_RESULTS.md).
Active P1/P1.5/P1.6 implementation plan and status:
[docs/P1_P1_5_PLAN.md](docs/P1_P1_5_PLAN.md).
Initial A2 training result: [docs/P1_RESULTS.md](docs/P1_RESULTS.md).
Evaluation protocol, shared-noise analytic fix, signed projections and C
stability diagnostics: [docs/P1_DIAGNOSTICS.md](docs/P1_DIAGNOSTICS.md).
Research questions (representation vs observation update):
[docs/RESEARCH_VISION.md](docs/RESEARCH_VISION.md).

## Environment

On the 252 server the project uses the existing environment:

```bash
~/venv/bin/python -m pip install -r requirements.txt
```

CPU-only data work can run directly.  Any GPU job must go through Slurm
(`run -g 1 -t 1h --name <name> <cmd>`); long jobs use `run --bg` only after
checkpoint + resume has been implemented and accepted.

## Data

SEVIR raw files are stored in HDF5 files with the layout
`file[<modality>][<file_index>]` of shape `(H, W, 49)`; each raw file also stores
an `id` dataset whose order matches the catalog `file_index`:

```text
/data4/liaozheyu/data/sevir/
├── CATALOG.csv
├── vil/YYYY/SEVIR_VIL_*.h5        # uint8, 384 x 384, 255 = missing
├── ir069/YYYY/SEVIR_IR069_*.h5    # int16, 192 x 192, -32768 = missing, x0.01 degC
├── ir107/YYYY/SEVIR_IR107_*.h5
└── manifests/                     # generated split/window metadata
```

`CATALOG.csv` is needed.  Raw files are listed at
`s3://sevir` (`--no-sign-request`) and are **not** committed to Git.  The full
three-modality archive is about 245 GB; the files needed by the current
manifest are about 215 GB.  IR069/IR107 only become available from
2018-01-19, so multimodal experiments start then.

### Splits and windows

Events are split by event start time (`time_utc`), never by window:

| split | event start time |
|---|---|
| train | before 2019-01-01 |
| val | 2019-01-01 to 2019-05-31 |
| test | 2019-06-01 and later |

The official SEVIR nowcasting benchmark uses 2019-06-01 as the train/test
cutoff.  Our `train`/`val` refinement deliberately carves validation out of the
pre-June period.  For strict comparison with official baselines, sum
train + val, or use the `official` split option in the manifest builder.

Default windows follow the official generator: 3 windows per 49-frame event,
starting at frames 0, 12 and 24 (13 input frames + 12 target frames).  The
manifest builder can also enumerate all 25 possible windows.  Keeping all
windows of an event in one split prevents temporal leakage.

### Preprocessing (fixed for v1)

- VIL: missing if 255; valid values divided by 254 and stored in `[0, 1]`;
  missing pixels are filled with 0 and excluded from every loss by a mask.
- IR069/IR107: missing if int16 minimum (-32768); valid values converted to
  degrees C with the official 0.01 factor, standardized using training-split
  valid-pixel mean/std; masked positions are filled with 0.
- IR input is bilinearly resized from 192x192 to 384x384 for the encoder; masks
  are resized with nearest-neighbour.  The original 192x192 resolution is kept
  in the manifest metadata.
- All per-sample tensors use `[C, T, H, W]`; the model uses `[B, C, T, H, W]`.
- The dataset returns validity masks.  Following the plan, the v1 encoder
  receives zero-filled values (1 channel per modality); feeding masks as extra
  input channels is reserved as an ablation.

Events whose catalog ID appears more than once for a modality are dropped,
mirroring the official `SEVIRSequence` reader.  The current manifest has
12,824 three-modality events and 38,472 windows with the default three windows
per event.

## Repository layout

```text
configs/                  base + deterministic/local/hierarchical variants
sevir_hwlm/
├── config.py             YAML config loader with `extends`
├── data/
│   ├── catalog.py        catalog parsing, event split, window manifest
│   ├── preprocessing.py  VIL/IR decoding, masks, resizing
│   ├── sevir_dataset.py  PyTorch Dataset for raw SEVIR HDF5 windows
│   └── datamodule.py     collate + DataLoader factory
├── models/               causal 3D encoders, gated fusion, ConvGRU, decoder
├── losses/               masked MSE/MAE
├── metrics/              deterministic per-lead MSE/MAE
└── trainers/             checkpoint/RNG helpers, scheduler, training loop
scripts/                  manifest, stats, inspect, download, train, evaluate
tests/                    unit tests (synthetic SEVIR fixtures)
docs/                     notes and decisions
```

## Build the split/window manifest

```bash
cd /data4/liaozheyu/dsh-workspace/weather_latent_world_model
~/venv/bin/python scripts/build_manifest.py --config configs/base.yaml
```

This writes `events.csv`, `windows.csv` and `summary.json` under
`data.manifest_dir` (default `/data4/liaozheyu/data/sevir/manifests`).  If the
manifest already exists and the config has not changed, skip rebuilding.

## Download raw files

`scripts/download_sevir.py` derives the required raw HDF5 files from the
manifest and downloads them from the public S3 bucket with resumable parallel
range requests:

```bash
~/venv/bin/python scripts/download_sevir.py --config configs/base.yaml --dry-run
~/venv/bin/python scripts/download_sevir.py --config configs/base.yaml
```

Use `--only-splits train` or `--include <substring>` to stage the download.

For staged experiments, build a manifest restricted to files that are already
on disk:

```bash
~/venv/bin/python scripts/make_subset_manifest.py --config configs/base.yaml \
  --out-dir /data4/liaozheyu/data/sevir/manifests/dev_block --present
~/venv/bin/python scripts/compute_ir_stats.py --config configs/base.yaml \
  --manifest /data4/liaozheyu/data/sevir/manifests/dev_block/events.csv \
  --present-only --out /data4/liaozheyu/data/sevir/manifests/dev_block/ir_stats.json
```

Then pass `--manifest-dir` and `--ir-stats-path` to `scripts/train.py` for a
smoke run on that subset.  Do not use such a subset for final reported results.

## Deterministic baseline (Milestone 2)

The Stage A model is the planned deterministic latent state-space model:

- three independent causal 3D CNN encoders + per-timestep GAP gated fusion;
- deterministic prior/posterior mean networks around a ConvGRU state;
- a shared 2D VIL decoder;
- 13 posterior updates, then 12 prior-only autoregressive rollout steps.

The per-time GroupNorm in the 3D encoders is deliberate: a normal 5D GroupNorm
would normalize across the time axis and leak future frames into earlier
features.

```bash
# GPU commands on 252 must go through Slurm
run -g 1 -t 30m --name wlwm-overfit ~/venv/bin/python scripts/train.py \
  --config configs/deterministic.yaml --output-dir outputs/overfit \
  --epochs 50 --max-train-windows 16 --max-val-windows 16

run -g 1 -t 15m --name wlwm-eval ~/venv/bin/python scripts/evaluate.py \
  --checkpoint outputs/overfit/best.pt --split val --max-windows 16
```

`scripts/train.py` resumes automatically from `latest.pt` in the output
directory and saves optimizer/scheduler/RNG state, run metadata, and
`metrics.jsonl`.  It handles SIGUSR1 by setting a flag, saving at the next safe
point, and exiting; the same command can continue from the saved state.
A real-data partial-VIL debug-split SIGUSR1 acceptance is recorded in
[docs/VALIDATION.md](docs/VALIDATION.md).

The evaluator reports pooled per-lead masked MSE/MAE on the encoded VIL scale
and CSI/POD/SUCR/BIAS at the SEVIR thresholds (16, 74, 133, 160, 181, 219,
using `>=`); thresholds with zero support within a lead are reported as null.

Measured on one RTX 5090 (32 GB), 384x384, AMP, including the optional
reconstruction branch: batch 4 peaks at about 25.7 GB.  A first one-shot shape
test reported about 2.6 s per optimizer step, but a warmed synthetic benchmark
measures 0.282 s/step (0.334 s/step for the local Gaussian model), real
partial-data overfit about 0.48–0.51 s/step, and
trainer logs about 0.3–0.46 s/step.  The full 19,038-window train split at batch
4 (4,760 steps/epoch) is therefore roughly 22–38 min per epoch, or 30–51 h of
training for 80 epochs plus validation.  The earlier 11-day estimate is
superseded; full-data I/O still needs to be measured, and DDP should be
re-evaluated rather than assumed necessary.

A prepared Stage A pilot config is `configs/pilot_stage_a.yaml` (20 epochs,
256-window validation subset, early stopping patience 6).  It assumes the 2018
train block and the 2019 Jan-Jun validation block are already on disk; build
the combined dev manifest and train-only IR stats with
`scripts/prepare_official_pilot_data.py`, which refuses to finish until both
train and val events have all raw files present.

The staged local/hierarchical pilots use `configs/pilot_stage_b.yaml`
(initialize from Stage A with `--init-from`) and `configs/pilot_stage_c.yaml`
(initialize from Stage B with `--init-from`), also 20 epochs and a 256-window
validation subset.

## Local Gaussian (Milestone 3)

The local Gaussian RSSM adds diagonal Gaussian prior/posterior means and
variances, a `logvar_y` decoder head, analytic diagonal KL, and masked Gaussian
NLL.  It can initialize shared Stage A weights with:

```bash
~/venv/bin/python scripts/train.py --config configs/local_rssm.yaml \
  --manifest-dir ... --ir-stats-path ... --output-dir outputs/stage_b \
  --init-from outputs/stage_a/best.pt
```

The default KL reduction is per-latent-dimension mean with `kl_beta_max=0.1`;
sum reduction remains configurable and both scales are logged.  The evaluator
now supports local Gaussian checkpoints and reports masked Gaussian NLL
(normalized VIL scale) in addition to MSE/MAE and threshold metrics.  Formal
local-Gaussian results remain pending the full staged data and Stage A pilot.

## Hierarchical Gaussian (Milestone 4)

The hierarchical RSSM adds a K=8 diagonal Gaussian global factor.  Global
prior/posterior MLPs consume pooled deterministic state and (for the
posterior) observation features; separate prior/posterior loading networks
produce `[B, C, H, W, K]` loadings for the local mean.  Local conditional
logvar is kept independent of `g` so the expected local KL stays analytic; the
total hierarchical KL is `KL(q(g)||p(g)) + E_q(g)[KL(q(z|g)||p(z|g))]` and is
normalized per D+K latent dimension for training.  Checkpoints can be
initialized from Stage A or Local Gaussian weights with `--init-from`.

The evaluator reports masked NLL plus global/local/total KL for hierarchical
checkpoints.  On RTX 5090, the full 384x384 model runs at batch 4 (AMP) in
about 0.396 s/step with peak allocated memory near 24.95 GB.  Formal M4
training and loading-map/covariance diagnostics remain pending.

## Probabilistic evaluation (Milestone 5)

`scripts/evaluate_probabilistic.py` runs independent full stochastic rollouts
for local/hierarchical checkpoints and reports deterministic metrics on the
predictive mixture mean, mixture Gaussian NLL, ensemble/ Gaussian-mean CRPS,
empirical coverage and variogram score:

```bash
run -g 1 -t 2h --name wlwm-prob-eval ~/venv/bin/python \
  scripts/evaluate_probabilistic.py --checkpoint outputs/stage_b/best.pt \
  --split val --mc-samples 20 --batch-size 1 --amp
```

The default MC count is the checkpoint config's `evaluation.mc_samples`
(20).  Batch size defaults to 1 for memory; use `--max-windows` for a quick
subset.  Add `--reliability` for a 10%..90% coverage curve.  Metric definitions
and remaining diagnostic work are
in [docs/M5_PLAN.md](docs/M5_PLAN.md).  Ablation training runs (Model A/B/C,
VIL-only, K variants, no-loading/reconstruction variants) remain to be run on
the complete data; their configs are listed in
[docs/ABLATIONS.md](docs/ABLATIONS.md).

To test missing-modality forecasts, pass `--drop-modalities ir069 ir107` to
`evaluate.py` or `evaluate_probabilistic.py`; dropped inputs are zero-filled in
normalized space and excluded by the fusion gate.

Collect multiple evaluation JSONs into one CSV/Markdown comparison table:

```bash
~/venv/bin/python scripts/summarize_evaluations.py outputs/run_a outputs/run_b \
  --out-csv outputs/eval_summary.csv --out-md outputs/eval_summary.md
```

Plot train/validation curves from a trainer `metrics.jsonl`:

```bash
~/venv/bin/python scripts/plot_training_curves.py outputs/run_a/metrics.jsonl \
  --out outputs/run_a_training_curves.png
```

## Tests

```bash
~/venv/bin/python -m pytest -q
```

The tests create tiny synthetic HDF5 files in the `SEVIR` raw layout; no real
data is required.

A persistent synthetic smoke dataset (6 events across all splits, 18 windows)
can be generated for a GPU/end-to-end check:

```bash
~/venv/bin/python scripts/make_smoke_data.py --data-root /data4/liaozheyu/data/sevir --name _smoke
```

Then pass `--manifest-dir .../_smoke/manifests` and
`--ir-stats-path .../_smoke/manifests/ir_stats.json` to `scripts/train.py`.

For the plan's small-batch overfit test (no validation split), use:

```bash
run -g 1 -t 10m --name wlwm-overfit ~/venv/bin/python scripts/overfit_small_batch.py \
  --config configs/deterministic.yaml --manifest-dir <manifest_dir> \
  --ir-stats-path <ir_stats.json> --windows 16 --batch-size 4 --steps 100
```

Pass `--config configs/local_rssm.yaml` to run the same overfit smoke with the
local Gaussian NLL+KL objective.
