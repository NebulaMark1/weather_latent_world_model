from __future__ import annotations

from pathlib import Path

import torch

from sevir_hwlm.config import load_config
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll
from sevir_hwlm.metrics.probabilistic import (
    gaussian_mixture_crps_u_statistic,
    regional_gaussian_mixture_moments,
    regional_mean,
)
from sevir_hwlm.models.conv_gru import ConvGRU
from sevir_hwlm.models.decoder import Decoder
from sevir_hwlm.models.dynamics import LocalGaussianPosterior, LocalGaussianPrior
from sevir_hwlm.models.encoder import ObservationEncoder
from sevir_hwlm.models.global_factor import (
    GlobalFactorPosterior,
    GlobalFactorPrior,
    LoadingPosterior,
    LoadingPrior,
)
from sevir_hwlm.models.world_model import (
    HierarchicalGaussianWorldModel,
    build_world_model,
    load_stage_a_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def _hierarchical_model(
    channels: int = 32, k: int = 4, use_global_loading: bool = True
) -> HierarchicalGaussianWorldModel:
    return HierarchicalGaussianWorldModel(
        encoder=ObservationEncoder(
            modalities=("vil", "ir069", "ir107"),
            latent_channels=channels,
            num_res_blocks=1,
            norm_groups=8,
        ),
        transition=ConvGRU(hidden_channels=channels, input_channels=channels),
        prior=LocalGaussianPrior(
            latent_channels=channels, num_blocks=1, norm_groups=8
        ),
        posterior=LocalGaussianPosterior(
            latent_channels=channels,
            obs_channels=channels,
            num_blocks=1,
            norm_groups=8,
        ),
        decoder=Decoder(
            latent_channels=channels,
            predict_logvar=True,
            norm_groups=8,
        ),
        global_prior=GlobalFactorPrior(
            latent_channels=channels, global_dim=k, hidden_channels=channels
        ),
        global_posterior=GlobalFactorPosterior(
            latent_channels=channels,
            obs_channels=channels,
            global_dim=k,
            hidden_channels=channels,
        ),
        loading_prior=LoadingPrior(
            latent_channels=channels,
            global_dim=k,
            hidden_channels=64,
            norm_groups=8,
        ),
        loading_posterior=LoadingPosterior(
            latent_channels=channels,
            obs_channels=channels,
            global_dim=k,
            hidden_channels=64,
            norm_groups=8,
        ),
        global_dim=k,
        input_frames=13,
        forecast_frames=12,
        use_global_loading=use_global_loading,
    )


def test_hierarchical_model_shapes_and_kl() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        out = model(vil, ir069, ir107)
    assert out["pred_mean"].shape == (1, 12, 1, 32, 32)
    assert out["pred_logvar"].shape == (1, 12, 1, 32, 32)
    assert out["latent_states"].shape == (1, 13, 32, 4, 4)
    assert out["future_latent_states"].shape == (1, 12, 32, 4, 4)
    assert out["global_factors"].shape == (1, 13, 4)
    assert out["future_global_factors"].shape == (1, 12, 4)
    assert out["posterior_global_mu"].shape == (1, 13, 4)
    assert out["future_global_logvar"].shape == (1, 12, 4)
    assert out["kl_global"].shape == (1,)
    assert out["kl_local"].shape == (1,)
    assert out["kl_total"].shape == (1,)
    assert out["kl_global_per_step"].shape == (1, 13)
    assert out["kl_local_per_step"].shape == (1, 13)
    assert out["kl_total_per_dim"].shape == (1, 13)
    assert (out["kl_global_per_step"] >= 0).all()
    assert (out["kl_local_per_step"] >= 0).all()
    assert torch.isfinite(out["kl_total"]).all()
    assert out["pred_logvar"].min() >= -10.0
    assert out["pred_logvar"].max() <= 5.0


def test_hierarchical_model_gradients_include_global_and_loading() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    out = model(vil, ir069, ir107)
    target = torch.rand(1, 12, 1, 32, 32)
    mask = torch.ones_like(target, dtype=torch.bool)
    recon_target = torch.rand(1, 13, 1, 32, 32)
    recon_mask = torch.ones_like(recon_target, dtype=torch.bool)
    loss = masked_gaussian_nll(
        out["pred_mean"], out["pred_logvar"], target, mask
    )
    loss = loss + masked_gaussian_nll(
        out["recon_mean"], out["recon_logvar"], recon_target, recon_mask
    )
    loss = loss + 0.001 * out["kl_total"].mean()
    loss.backward()
    for component in (
        "encoder",
        "transition",
        "prior",
        "posterior",
        "decoder",
        "global_prior",
        "global_posterior",
        "loading_prior",
        "loading_posterior",
    ):
        grads = [
            p.grad
            for p in getattr(model, component).parameters()
            if p.grad is not None
        ]
        assert grads, component
        assert any(g.abs().sum() > 0 for g in grads), component


def test_hierarchical_sampling_reproducible_and_imagine_without_encoder() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model().eval()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    torch.manual_seed(7)
    with torch.no_grad():
        a = model(vil, ir069, ir107)
    torch.manual_seed(7)
    with torch.no_grad():
        b = model(vil, ir069, ir107)
    assert torch.equal(a["pred_mean"], b["pred_mean"])
    assert torch.equal(a["global_factors"], b["global_factors"])

    state = torch.randn(1, 32, 4, 4)

    def _forbidden(*args, **kwargs):
        raise RuntimeError("encoder must not run during imagination")

    model.encoder.forward = _forbidden  # type: ignore[method-assign]
    pred, final_state = model.imagine(state, steps=12)
    assert pred[0].shape == (1, 12, 1, 32, 32)
    assert pred[1].shape == (1, 12, 1, 32, 32)
    assert final_state.shape == (1, 32, 4, 4)


def test_hierarchical_interventions_share_rng_and_use_conditional_means() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model().eval()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        torch.manual_seed(123)
        normal = model(vil, ir069, ir107)
        state_normal = torch.get_rng_state()

        variants = {
            "global_mean": {"sample_global": False},
            "local_mean": {"sample_local": False},
            "all_mean": {"sample_global": False, "sample_local": False},
            "global_history_mean": {"global_mean_history": True},
            "global_future_mean": {"global_mean_future": True},
            "global_both_mean": {
                "global_mean_history": True,
                "global_mean_future": True,
            },
        }
        outputs = {}
        for name, kwargs in variants.items():
            torch.manual_seed(123)
            outputs[name] = model(vil, ir069, ir107, **kwargs)
            # Every flag combination consumes the same base noise stream.
            assert torch.equal(state_normal, torch.get_rng_state()), name

        torch.manual_seed(123)
        no_sample = model(vil, ir069, ir107, sample=False)
        state_no_sample = torch.get_rng_state()

    # Mean-only latent interventions still consume random draws, so their RNG
    # state matches normal sampling, while sample=False does not.
    assert not torch.equal(state_no_sample, state_normal)
    # all_mean with sample=True must match sample=False predictions.
    assert torch.equal(no_sample["pred_mean"], outputs["all_mean"]["pred_mean"])
    assert torch.equal(
        no_sample["latent_states"], outputs["all_mean"]["latent_states"]
    )
    assert torch.equal(
        no_sample["future_latent_states"],
        outputs["all_mean"]["future_latent_states"],
    )
    # The interventions should actually change the sampled rollout.
    for name in (
        "global_mean",
        "local_mean",
        "all_mean",
        "global_history_mean",
        "global_future_mean",
        "global_both_mean",
    ):
        assert not torch.equal(
            normal["pred_mean"], outputs[name]["pred_mean"]
        ), name


def test_hierarchical_builder_and_stage_a_loading() -> None:
    cfg = load_config(ROOT / "configs/hierarchical_rssm.yaml")
    model = build_world_model(cfg)
    assert isinstance(model, HierarchicalGaussianWorldModel)

    tiny = _hierarchical_model()
    # Build a matching deterministic Stage A state dict and load its shared keys.
    from sevir_hwlm.models.dynamics import DeterministicPosterior, DeterministicPrior
    from sevir_hwlm.models.world_model import DeterministicWorldModel

    det = DeterministicWorldModel(
        encoder=ObservationEncoder(
            modalities=("vil", "ir069", "ir107"),
            latent_channels=32,
            num_res_blocks=1,
            norm_groups=8,
        ),
        transition=ConvGRU(hidden_channels=32, input_channels=32),
        prior=DeterministicPrior(latent_channels=32, num_blocks=1, norm_groups=8),
        posterior=DeterministicPosterior(
            latent_channels=32,
            obs_channels=32,
            num_blocks=1,
            norm_groups=8,
        ),
        decoder=Decoder(latent_channels=32, norm_groups=8),
        input_frames=13,
        forecast_frames=12,
    )
    missing = load_stage_a_weights(tiny, det.state_dict())
    assert missing
    assert any("global" in key or "loading" in key or "logvar" in key for key in missing)


def test_regional_u_crps_gradients_reach_latent_and_loading() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model().eval()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    target = torch.rand(1, 12, 1, 32, 32)
    mask = torch.ones(1, 12, 1, 32, 32, dtype=torch.bool)
    outs = [model(vil, ir069, ir107) for _ in range(2)]
    means = torch.stack([out["pred_mean"] for out in outs], dim=0)
    logvars = torch.stack([out["pred_logvar"] for out in outs], dim=0)
    moments = regional_gaussian_mixture_moments(
        means, logvars, mask, 4, return_components=True
    )
    target_region, _ = regional_mean(target, mask, 4)
    losses = gaussian_mixture_crps_u_statistic(
        target_region,
        moments["component_means"],
        moments["component_vars"],
    )
    losses.mean().backward()
    for component in (
        "encoder",
        "transition",
        "prior",
        "posterior",
        "decoder",
        "global_prior",
        "global_posterior",
        "loading_prior",
        "loading_posterior",
    ):
        grads = [
            p.grad
            for p in getattr(model, component).parameters()
            if p.grad is not None
        ]
        assert grads, component
        assert any(g.abs().sum() > 0 for g in grads), component


def test_hierarchical_no_global_loading_ablation() -> None:
    torch.manual_seed(0)
    model = _hierarchical_model(use_global_loading=False)
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    out = model(vil, ir069, ir107)
    target = torch.rand(1, 12, 1, 32, 32)
    mask = torch.ones_like(target, dtype=torch.bool)
    loss = masked_gaussian_nll(
        out["pred_mean"], out["pred_logvar"], target, mask
    )
    loss = loss + 0.001 * out["kl_total"].mean()
    loss.backward()
    for component in ("loading_prior", "loading_posterior"):
        grads = [
            p.grad
            for p in getattr(model, component).parameters()
            if p.grad is not None
        ]
        assert not any(g.abs().sum() > 0 for g in grads), component
