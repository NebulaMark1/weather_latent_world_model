#!/usr/bin/env python
"""Extract local/global uncertainty diagnostics from one validation window."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sevir_hwlm.analysis.diagnostics import (  # noqa: E402
    global_covariance_diagonal,
    loading_rms,
    variance_from_logvar,
)
from sevir_hwlm.data.datamodule import collate_batch, create_dataset  # noqa: E402
from sevir_hwlm.models.world_model import build_world_model  # noqa: E402
from sevir_hwlm.trainers.checkpoint import load_torch_state  # noqa: E402


def _stats(values: torch.Tensor) -> dict[str, float]:
    values = values.float()
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std().item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
    }


def _mean_series(values: torch.Tensor) -> list[float]:
    return [float(v) for v in values.float().mean(dim=tuple(range(1, values.ndim))).tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_torch_state(checkpoint_path)
    cfg = checkpoint["config"]
    if not cfg["model"].get("use_local_gaussian", False):
        raise SystemExit("uncertainty diagnostics require a local/hierarchical model")
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(args.amp) and device.type == "cuda"
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    dataset = create_dataset(cfg, args.split, max_windows=1, seed=seed)
    if len(dataset) == 0:
        raise SystemExit(f"split {args.split!r} is empty")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    batch = next(iter(loader))
    batch = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    model = build_world_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    input_modalities = tuple(
        cfg["data"].get("input_modalities", ("vil", "ir069", "ir107"))
    )
    t_steps = int(model.input_frames)
    f_steps = int(model.forecast_frames)
    is_hierarchical = hasattr(model, "global_prior")
    has_loading = bool(getattr(model, "use_global_loading", False))

    prior_logvars: list[torch.Tensor] = []
    posterior_logvars: list[torch.Tensor] = []
    prior_loadings: list[torch.Tensor] = []
    posterior_loadings: list[torch.Tensor] = []

    def _logvar_hook(store: list[torch.Tensor]):
        def hook(_module, _inputs, output):
            store.append(output[1].detach() if isinstance(output, tuple) else output.detach())
        return hook

    def _tensor_hook(store: list[torch.Tensor]):
        def hook(_module, _inputs, output):
            store.append(output.detach())
        return hook

    handles = [
        model.prior.register_forward_hook(_logvar_hook(prior_logvars)),
        model.posterior.register_forward_hook(_logvar_hook(posterior_logvars)),
    ]
    if is_hierarchical and has_loading:
        handles.extend(
            [
                model.loading_prior.register_forward_hook(
                    _tensor_hook(prior_loadings)
                ),
                model.loading_posterior.register_forward_hook(
                    _tensor_hook(posterior_loadings)
                ),
            ]
        )
    with torch.no_grad():
        with torch.amp.autocast(
            device_type="cuda", dtype=torch.float16, enabled=use_amp
        ):
            out = model(
                **{m: batch[f"{m}_input"] for m in input_modalities},
                reconstruct=True,
            )
    for handle in handles:
        handle.remove()

    if len(prior_logvars) != t_steps + f_steps:
        raise RuntimeError(
            f"expected {t_steps + f_steps} prior calls, got {len(prior_logvars)}"
        )
    if len(posterior_logvars) != t_steps:
        raise RuntimeError(
            f"expected {t_steps} posterior calls, got {len(posterior_logvars)}"
        )
    local_post_var = variance_from_logvar(torch.stack(posterior_logvars))
    local_prior_var = variance_from_logvar(
        torch.stack(prior_logvars[:t_steps])
    )
    local_future_var = variance_from_logvar(
        torch.stack(prior_logvars[t_steps:])
    )
    decoder_recon_var = variance_from_logvar(out["recon_logvar"]).transpose(0, 1)
    decoder_pred_var = variance_from_logvar(out["pred_logvar"]).transpose(0, 1)

    arrays: dict[str, np.ndarray] = {
        "local_posterior_var": local_post_var.cpu().numpy(),
        "local_prior_var": local_prior_var.cpu().numpy(),
        "local_future_var": local_future_var.cpu().numpy(),
        "decoder_recon_var": decoder_recon_var.cpu().numpy(),
        "decoder_pred_var": decoder_pred_var.cpu().numpy(),
    }
    summary: dict[str, object] = {
        "checkpoint": str(checkpoint_path),
        "model_type": "hierarchical_gaussian" if is_hierarchical else "local_gaussian",
        "split": args.split,
        "seed": seed,
        "n_windows": 1,
        "global_factor_dim": int(getattr(model, "global_dim", 0)),
        "input_frames": t_steps,
        "forecast_frames": f_steps,
        "local_posterior_var": _stats(local_post_var),
        "local_prior_var": _stats(local_prior_var),
        "local_future_var": _stats(local_future_var),
        "decoder_recon_var": _stats(decoder_recon_var),
        "decoder_pred_var": _stats(decoder_pred_var),
    }
    series = {
        "local_posterior_var_mean": _mean_series(local_post_var),
        "local_prior_var_mean": _mean_series(local_prior_var),
        "local_future_var_mean": _mean_series(local_future_var),
        "decoder_recon_var_mean": _mean_series(decoder_recon_var),
        "decoder_pred_var_mean": _mean_series(decoder_pred_var),
    }

    global_post_var = global_prior_var = future_global_var = None
    if is_hierarchical:
        global_post_var = variance_from_logvar(
            out["posterior_global_logvar"]
        ).transpose(0, 1)
        global_prior_var = variance_from_logvar(
            out["prior_global_logvar"]
        ).transpose(0, 1)
        future_global_var = variance_from_logvar(
            out["future_global_logvar"]
        ).transpose(0, 1)
        arrays.update(
            {
                "global_posterior_logvar": out["posterior_global_logvar"]
                .squeeze(0)
                .cpu()
                .numpy(),
                "global_prior_logvar": out["prior_global_logvar"]
                .squeeze(0)
                .cpu()
                .numpy(),
                "future_global_logvar": out["future_global_logvar"]
                .squeeze(0)
                .cpu()
                .numpy(),
                "global_posterior_var": global_post_var.squeeze(1).cpu().numpy(),
                "global_prior_var": global_prior_var.squeeze(1).cpu().numpy(),
                "future_global_var": future_global_var.squeeze(1).cpu().numpy(),
            }
        )
        summary["global_posterior_var"] = _stats(global_post_var)
        summary["global_prior_var"] = _stats(global_prior_var)
        summary["future_global_var"] = _stats(future_global_var)
        series["global_posterior_var_mean"] = _mean_series(global_post_var)
        series["global_prior_var_mean"] = _mean_series(global_prior_var)
        series["future_global_var_mean"] = _mean_series(future_global_var)

        global_cov_post = global_cov_prior = future_global_cov = None
        if has_loading:
            if len(posterior_loadings) != t_steps:
                raise RuntimeError("posterior loading count mismatch")
            if len(prior_loadings) != t_steps + f_steps:
                raise RuntimeError("prior loading count mismatch")
            post_loading = torch.stack(posterior_loadings)
            prior_loading = torch.stack(prior_loadings[:t_steps])
            future_loading = torch.stack(prior_loadings[t_steps:])
            global_cov_post = torch.stack(
                [
                    global_covariance_diagonal(
                        post_loading[t], out["posterior_global_logvar"][:, t]
                    )
                    for t in range(t_steps)
                ]
            )
            global_cov_prior = torch.stack(
                [
                    global_covariance_diagonal(
                        prior_loading[t], out["prior_global_logvar"][:, t]
                    )
                    for t in range(t_steps)
                ]
            )
            future_global_cov = torch.stack(
                [
                    global_covariance_diagonal(
                        future_loading[t], out["future_global_logvar"][:, t]
                    )
                    for t in range(f_steps)
                ]
            )
            post_loading_rms = torch.stack(
                [loading_rms(post_loading[t]).squeeze(0) for t in range(t_steps)]
            )
            prior_loading_rms = torch.stack(
                [loading_rms(prior_loading[t]).squeeze(0) for t in range(t_steps)]
            )
            future_loading_rms = torch.stack(
                [loading_rms(future_loading[t]).squeeze(0) for t in range(f_steps)]
            )
            arrays.update(
                {
                    "posterior_loading_last": post_loading[-1].cpu().numpy(),
                    "prior_loading_last": prior_loading[-1].cpu().numpy(),
                    "future_loading_last": future_loading[-1].cpu().numpy(),
                    "global_covariance_posterior_last": global_cov_post[-1]
                    .cpu()
                    .numpy(),
                    "global_covariance_prior_last": global_cov_prior[-1]
                    .cpu()
                    .numpy(),
                    "global_covariance_future_last": future_global_cov[-1]
                    .cpu()
                    .numpy(),
                }
            )
            summary["global_covariance_posterior_var"] = _stats(global_cov_post)
            summary["global_covariance_prior_var"] = _stats(global_cov_prior)
            summary["future_global_covariance_var"] = _stats(future_global_cov)
            summary["posterior_loading_rms"] = _stats(post_loading_rms)
            summary["prior_loading_rms"] = _stats(prior_loading_rms)
            summary["future_loading_rms"] = _stats(future_loading_rms)
            series["global_covariance_posterior_mean"] = _mean_series(global_cov_post)
            series["global_covariance_prior_mean"] = _mean_series(global_cov_prior)
            series["future_global_covariance_mean"] = _mean_series(future_global_cov)
            series["posterior_loading_rms_mean"] = [
                float(v) for v in post_loading_rms.mean(dim=(1, 2, 3)).tolist()
            ]
            series["prior_loading_rms_mean"] = [
                float(v) for v in prior_loading_rms.mean(dim=(1, 2, 3)).tolist()
            ]
            series["future_loading_rms_mean"] = [
                float(v) for v in future_loading_rms.mean(dim=(1, 2, 3)).tolist()
            ]

    out_dir = Path(
        args.out_dir or checkpoint_path.parent / "uncertainty"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "maps.npz", **arrays)
    summary["series"] = series
    summary["files"] = {
        "maps": "maps.npz",
        "summary": "summary.json",
        "variance_by_lead": "variance_by_lead.png",
        "posterior_maps_last": "posterior_maps_last.png",
        "global_variance_by_step": "global_variance_by_step.png"
        if is_hierarchical
        else None,
        "decoder_var_by_lead": "decoder_var_by_lead.png",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    x_obs = np.arange(t_steps)
    x_future = np.arange(t_steps, t_steps + f_steps)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_obs, series["local_posterior_var_mean"], label="posterior local")
    ax.plot(x_obs, series["local_prior_var_mean"], label="prior local (obs)")
    ax.plot(x_future, series["local_future_var_mean"], label="prior local (future)")
    ax.set_yscale("log")
    ax.set_xlabel("latent step")
    ax.set_ylabel("mean local variance")
    ax.set_title("Local variance by step")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "variance_by_lead.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_obs, series["decoder_recon_var_mean"], label="recon")
    ax.plot(x_future, series["decoder_pred_var_mean"], label="forecast")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("mean decoder variance")
    ax.set_title("Decoder conditional variance by step")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "decoder_var_by_lead.png", dpi=140)
    plt.close(fig)

    panels = [("posterior local mean", local_post_var[-1, 0].mean(0))]
    if is_hierarchical and has_loading:
        panels.append(
            (
                "posterior loading RMS",
                loading_rms(post_loading[-1]).squeeze(0).mean(0),
            )
        )
        panels.append(
            (
                "global covariance",
                global_cov_post[-1, 0].mean(0),
            )
        )
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image.cpu().numpy(), origin="lower")
        axis.set_title(title)
    fig.tight_layout()
    fig.savefig(out_dir / "posterior_maps_last.png", dpi=140)
    plt.close(fig)

    if is_hierarchical:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        mats = [
            ("posterior global var", global_post_var.squeeze(1)),
            ("prior global var", global_prior_var.squeeze(1)),
            ("future global var", future_global_var.squeeze(1)),
        ]
        for axis, (title, mat) in zip(axes, mats):
            image = axis.imshow(mat.cpu().numpy().T, aspect="auto", origin="lower")
            axis.set_title(title)
            axis.set_xlabel("step")
            axis.set_ylabel("K")
            fig.colorbar(image, ax=axis)
        fig.tight_layout()
        fig.savefig(out_dir / "global_variance_by_step.png", dpi=140)
        plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
