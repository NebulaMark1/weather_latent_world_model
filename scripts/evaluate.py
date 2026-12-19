#!/usr/bin/env python
"""Evaluate a deterministic or local-Gaussian checkpoint on a split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.losses.gaussian_nll import gaussian_nll_per_frame  # noqa: E402
from sevir_hwlm.metrics.deterministic import (  # noqa: E402
    finalize_regression_metrics,
    masked_regression_sums,
)
from sevir_hwlm.metrics.thresholds import (  # noqa: E402
    finalize_threshold_metrics,
    threshold_counts,
)
from sevir_hwlm.metrics.probabilistic import gaussian_crps  # noqa: E402
from sevir_hwlm.losses.masked import (  # noqa: E402
    average_valid_frames,
    per_frame_masked_mean,
)
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument(
        "--manifest-csv",
        default=None,
        help="optional window manifest CSV (e.g. independent event subset)",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--drop-modalities",
        nargs="+",
        default=[],
        choices=["vil", "ir069", "ir107"],
        help="zero and mask input modalities for missing-modality tests",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_torch_state(checkpoint_path)
    cfg = checkpoint["config"]
    model_cfg = cfg["model"]
    local_gaussian = bool(model_cfg.get("use_local_gaussian", False))
    use_global = bool(model_cfg.get("use_global_gaussian", False))
    a2_gaussian = bool(model_cfg.get("use_a2_gaussian", False))
    gaussian_output = local_gaussian or a2_gaussian

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    training = cfg["training"]
    batch_size = int(args.batch_size or training.get("batch_size", 4))
    num_workers = int(
        args.num_workers
        if args.num_workers is not None
        else training.get("num_workers", 4)
    )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    dataset = create_dataset(
        cfg,
        args.split,
        max_windows=args.max_windows,
        manifest_path=args.manifest_csv,
        seed=seed,
    )
    if len(dataset) == 0:
        raise SystemExit(f"split {args.split!r} is empty")
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
        **loader_kwargs,
    )

    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    drop_set = set(args.drop_modalities)
    effective_drop = [
        modality for modality in model.encoder.modalities if modality in drop_set
    ]

    n_leads = int(cfg["model"].get("forecast_frames", 12))
    squared = [0.0] * n_leads
    absolute = [0.0] * n_leads
    counts = [0.0] * n_leads
    thresholds = [float(t) for t in cfg.get("evaluation", {}).get(
        "thresholds", [16, 74, 133, 160, 181, 219]
    )]
    th_hits = [[0.0] * n_leads for _ in thresholds]
    th_misses = [[0.0] * n_leads for _ in thresholds]
    th_false_alarms = [[0.0] * n_leads for _ in thresholds]
    nll_per_lead = [0.0] * n_leads
    nll_valid_frames = [0.0] * n_leads
    nll_total = 0.0
    nll_total_frames = 0.0
    crps_per_lead = [0.0] * n_leads
    crps_valid_frames = [0.0] * n_leads
    crps_total = 0.0
    crps_total_frames = 0.0
    kl_sums: dict[str, float] = {}
    n_windows = 0
    window_ids: list[str] = []
    event_ids: set[str] = set()
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device, non_blocking=True)
                if torch.is_tensor(value)
                else value
                for key, value in batch.items()
            }
            modality_mask = None
            if effective_drop:
                batch_size_now = int(
                    batch[f"{model.encoder.modalities[0]}_input"].shape[0]
                )
                modality_mask = torch.ones(
                    (batch_size_now, len(model.encoder.modalities)),
                    device=device,
                )
                for index, modality in enumerate(model.encoder.modalities):
                    if modality in drop_set:
                        batch[f"{modality}_input"] = torch.zeros_like(
                            batch[f"{modality}_input"]
                        )
                        modality_mask[:, index] = 0.0
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                out = model(
                    **{m: batch[f"{m}_input"] for m in input_modalities},
                    reconstruct=False,
                    modality_mask=modality_mask,
                )
                pred = out["pred_mean"].float()
            target = batch["vil_target"].permute(0, 2, 1, 3, 4).float()
            mask = batch["vil_target_mask"].permute(0, 2, 1, 3, 4)
            window_ids.extend(str(value) for value in batch.get("window_id", []))
            event_ids.update(str(value) for value in batch.get("event_id", []))
            if gaussian_output:
                per_frame, valid = gaussian_nll_per_frame(
                    pred, out["pred_logvar"].float(), target, mask
                )
                for k in range(n_leads):
                    finite = valid[:, k] > 0
                    nll_per_lead[k] += float(per_frame[finite, k].sum().item())
                    nll_valid_frames[k] += float(finite.sum().item())
                valid_any = valid > 0
                nll_total += float(per_frame[valid_any].sum().item())
                nll_total_frames += float(valid_any.sum().item())
                crps_values = gaussian_crps(
                    target, pred, out["pred_logvar"].float()
                )
                crps_frame, crps_valid = per_frame_masked_mean(
                    crps_values, mask
                )
                for k in range(n_leads):
                    finite = crps_valid[:, k] > 0
                    crps_per_lead[k] += float(
                        crps_frame[finite, k].sum().item()
                    )
                    crps_valid_frames[k] += float(finite.sum().item())
                crps_any = crps_valid > 0
                crps_total += float(crps_frame[crps_any].sum().item())
                crps_total_frames += float(crps_any.sum().item())
                for key in (
                    "kl_global",
                    "kl_local",
                    "kl_total",
                    "kl_global_per_dim",
                    "kl_local_per_dim",
                    "kl_total_per_dim",
                ):
                    if key in out:
                        kl_sums[key] = (
                            kl_sums.get(key, 0.0)
                            + float(out[key].mean().item()) * int(pred.shape[0])
                        )
            stats = masked_regression_sums(pred, target, mask, scale=254.0)
            for k in range(n_leads):
                squared[k] += float(stats["squared_error"][k].item())
                absolute[k] += float(stats["absolute_error"][k].item())
                counts[k] += float(stats["count"][k].item())
            th_stats = threshold_counts(
                pred, target, mask, thresholds=thresholds, scale=254.0
            )
            for ti, entry in enumerate(th_stats):
                for k in range(n_leads):
                    th_hits[ti][k] += float(entry["hits"][k].item())
                    th_misses[ti][k] += float(entry["misses"][k].item())
                    th_false_alarms[ti][k] += float(entry["false_alarms"][k].item())
            n_windows += int(pred.shape[0])

    metrics = finalize_regression_metrics(squared, absolute, counts)
    threshold_metrics = finalize_threshold_metrics(
        th_hits, th_misses, th_false_alarms, thresholds
    )
    record = {
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "n_windows": n_windows,
        "window_ids": window_ids,
        "event_ids": sorted(event_ids),
        "amp": use_amp,
        "model_type": (
            "hierarchical_gaussian"
            if use_global
            else "local_gaussian"
            if local_gaussian
            else "a2_gaussian"
            if a2_gaussian
            else "deterministic"
        ),
        "dropped_modalities": effective_drop,
        "missing_modality_fill": "zeros_normalized",
        "metrics": metrics,
        "threshold_metrics": threshold_metrics,
        "elapsed_sec": time.time() - t0,
    }
    if gaussian_output:
        record["gaussian_nll"] = {
            "scale": "normalized_vil",
            "mc_samples": 1,
            "per_lead": [
                nll_per_lead[k] / max(nll_valid_frames[k], 1.0)
                for k in range(n_leads)
            ],
            "overall": nll_total / max(nll_total_frames, 1.0),
        }
        record["gaussian_crps"] = {
            "scale": "normalized_vil",
            "per_lead": [
                crps_per_lead[k] / max(crps_valid_frames[k], 1.0)
                for k in range(n_leads)
            ],
            "overall": crps_total / max(crps_total_frames, 1.0),
        }
    if kl_sums:
        record["kl"] = {
            key: value / max(n_windows, 1) for key, value in kl_sums.items()
        }
    out_path = Path(
        args.out or checkpoint_path.parent / f"eval_{args.split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
