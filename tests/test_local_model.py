from __future__ import annotations

from pathlib import Path

import torch

from sevir_hwlm.config import load_config
from sevir_hwlm.losses.gaussian_nll import masked_gaussian_nll
from sevir_hwlm.models.conv_gru import ConvGRU
from sevir_hwlm.models.decoder import Decoder
from sevir_hwlm.models.dynamics import (
    DeterministicPosterior,
    DeterministicPrior,
    LocalGaussianPosterior,
    LocalGaussianPrior,
)
from sevir_hwlm.models.encoder import ObservationEncoder
from sevir_hwlm.models.world_model import (
    DeterministicWorldModel,
    LocalGaussianWorldModel,
    build_world_model,
    load_stage_a_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def _enc(channels: int) -> ObservationEncoder:
    return ObservationEncoder(
        modalities=("vil", "ir069", "ir107"),
        latent_channels=channels,
        num_res_blocks=1,
        norm_groups=8,
    )


def _local_model(channels: int = 32) -> LocalGaussianWorldModel:
    return LocalGaussianWorldModel(
        encoder=_enc(channels),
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
        input_frames=13,
        forecast_frames=12,
    )


def test_local_model_shapes_and_kl() -> None:
    torch.manual_seed(0)
    model = _local_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        out = model(vil, ir069, ir107)
    assert out["latent_states"].shape == (1, 13, 32, 4, 4)
    assert out["future_latent_states"].shape == (1, 12, 32, 4, 4)
    assert out["pred_mean"].shape == (1, 12, 1, 32, 32)
    assert out["pred_logvar"].shape == (1, 12, 1, 32, 32)
    assert out["recon_mean"].shape == (1, 13, 1, 32, 32)
    assert out["kl_local"].shape == (1,)
    assert out["kl_local_per_step"].shape == (1, 13)
    assert out["kl_local_per_dim"].shape == (1, 13)
    assert torch.isfinite(out["kl_local"]).all()
    assert (out["kl_local_per_step"] >= 0).all()
    assert out["pred_logvar"].min() >= -10.0
    assert out["pred_logvar"].max() <= 5.0


def test_local_model_sampling_reproducible() -> None:
    torch.manual_seed(0)
    model = _local_model().eval()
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
    assert torch.equal(a["latent_states"], b["latent_states"])


def test_local_model_local_mean_preserves_rng_and_matches_no_sample() -> None:
    torch.manual_seed(0)
    model = _local_model().eval()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        torch.manual_seed(123)
        normal = model(vil, ir069, ir107)
        state_normal = torch.get_rng_state()
        torch.manual_seed(123)
        local_mean = model(
            vil,
            ir069,
            ir107,
            sample=True,
            sample_local=False,
        )
        state_local_mean = torch.get_rng_state()
        torch.manual_seed(123)
        no_sample = model(vil, ir069, ir107, sample=False)
        state_no_sample = torch.get_rng_state()
    # Noise is still consumed in the mean-only mode, keeping RNG streams aligned.
    assert torch.equal(state_normal, state_local_mean)
    assert not torch.equal(state_normal, state_no_sample)
    assert not torch.equal(normal["latent_states"], local_mean["latent_states"])
    assert torch.equal(no_sample["pred_mean"], local_mean["pred_mean"])
    assert torch.equal(no_sample["latent_states"], local_mean["latent_states"])
    # sample=False is truly sampling-free; sample_local=False still consumes noise.
    torch.manual_seed(123)
    before = torch.get_rng_state()
    with torch.no_grad():
        model(vil, ir069, ir107, sample=False)
    assert torch.equal(before, torch.get_rng_state())


def test_local_model_gradients_include_new_heads() -> None:
    torch.manual_seed(0)
    model = _local_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    out = model(vil, ir069, ir107)
    forecast_target = torch.rand(1, 12, 1, 32, 32)
    forecast_mask = torch.ones_like(forecast_target, dtype=torch.bool)
    recon_target = torch.rand(1, 13, 1, 32, 32)
    recon_mask = torch.ones_like(recon_target, dtype=torch.bool)
    loss = masked_gaussian_nll(
        out["pred_mean"], out["pred_logvar"], forecast_target, forecast_mask
    )
    loss = loss + masked_gaussian_nll(
        out["recon_mean"], out["recon_logvar"], recon_target, recon_mask
    )
    loss = loss + 0.001 * out["kl_local"].mean()
    loss.backward()
    for component in ("encoder", "transition", "prior", "posterior", "decoder"):
        grads = [p.grad for p in getattr(model, component).parameters() if p.grad is not None]
        assert grads, f"no gradients for {component}"
        assert any(g.abs().sum() > 0 for g in grads)
    for name, param in model.named_parameters():
        if "logvar" in name:
            assert param.grad is not None, name
            assert param.grad.abs().sum() > 0, name


def test_local_imagine_does_not_call_encoder() -> None:
    torch.manual_seed(0)
    model = _local_model()
    state = torch.randn(1, 32, 4, 4)

    def _forbidden(*args, **kwargs):
        raise RuntimeError("encoder must not run during imagination")

    model.encoder.forward = _forbidden  # type: ignore[method-assign]
    pred, final_state = model.imagine(state, steps=12)
    assert pred[0].shape == (1, 12, 1, 32, 32)
    assert pred[1].shape == (1, 12, 1, 32, 32)
    assert final_state.shape == (1, 32, 4, 4)


def test_stage_a_weights_load_into_local_model() -> None:
    torch.manual_seed(0)
    channels = 32
    det = DeterministicWorldModel(
        encoder=_enc(channels),
        transition=ConvGRU(hidden_channels=channels, input_channels=channels),
        prior=DeterministicPrior(latent_channels=channels, num_blocks=1, norm_groups=8),
        posterior=DeterministicPosterior(
            latent_channels=channels,
            obs_channels=channels,
            num_blocks=1,
            norm_groups=8,
        ),
        decoder=Decoder(latent_channels=channels, norm_groups=8),
        input_frames=13,
        forecast_frames=12,
    )
    local = _local_model(channels)
    missing = load_stage_a_weights(local, det.state_dict())
    assert missing
    assert all("logvar" in key for key in missing)


def test_build_world_model_dispatch() -> None:
    deterministic = build_world_model(load_config(ROOT / "configs/deterministic.yaml"))
    local = build_world_model(load_config(ROOT / "configs/local_rssm.yaml"))
    assert isinstance(deterministic, DeterministicWorldModel)
    assert isinstance(local, LocalGaussianWorldModel)
