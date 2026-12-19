from __future__ import annotations

from pathlib import Path

import torch

from sevir_hwlm.config import load_config
from sevir_hwlm.models.conv_gru import ConvGRU
from sevir_hwlm.models.decoder import Decoder
from sevir_hwlm.models.dynamics import DeterministicPosterior, DeterministicPrior
from sevir_hwlm.models.encoder import Causal3DCNN, ObservationEncoder
from sevir_hwlm.models.fusion import GatedFusion
from sevir_hwlm.models.world_model import (
    A2GaussianWorldModel,
    DeterministicWorldModel,
    build_deterministic_model,
    build_world_model,
)

ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(reconstruction: bool = True) -> DeterministicWorldModel:
    channels = 32
    encoder = ObservationEncoder(
        modalities=("vil", "ir069", "ir107"),
        latent_channels=channels,
        num_res_blocks=1,
        norm_groups=8,
    )
    transition = ConvGRU(hidden_channels=channels, input_channels=channels)
    prior = DeterministicPrior(latent_channels=channels, num_blocks=1, norm_groups=8)
    posterior = DeterministicPosterior(
        latent_channels=channels, obs_channels=channels, num_blocks=1, norm_groups=8
    )
    decoder = Decoder(latent_channels=channels, out_channels=1, norm_groups=8)
    return DeterministicWorldModel(
        encoder=encoder,
        transition=transition,
        prior=prior,
        posterior=posterior,
        decoder=decoder,
        input_frames=13,
        forecast_frames=12,
        reconstruction=reconstruction,
    )


def test_world_model_shapes() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        out = model(vil, ir069, ir107, return_aux=True)
    assert out["latent_states"].shape == (1, 13, 32, 4, 4)
    assert out["future_latent_states"].shape == (1, 12, 32, 4, 4)
    assert out["pred_mean"].shape == (1, 12, 1, 32, 32)
    assert out["recon_mean"].shape == (1, 13, 1, 32, 32)
    assert out["modality_weights"].shape == (1, 13, 3)
    weights = out["modality_weights"]
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 13), atol=1e-5)
    with torch.no_grad():
        no_recon = model(vil, ir069, ir107, reconstruct=False)
    assert "recon_mean" not in no_recon
    assert torch.allclose(no_recon["pred_mean"], out["pred_mean"], atol=1e-6)


def test_encoder_is_temporally_causal() -> None:
    torch.manual_seed(0)
    encoder = Causal3DCNN(
        in_channels=1, latent_channels=32, num_res_blocks=1, norm_groups=8
    ).eval()
    x = torch.randn(1, 1, 13, 32, 32)
    changed = x.clone()
    changed[:, :, 12] += 1.0
    with torch.no_grad():
        y = encoder(x)
        y_changed = encoder(changed)
    assert torch.allclose(y[:, :, :12], y_changed[:, :, :12])
    assert not torch.allclose(y[:, :, 12], y_changed[:, :, 12])


def test_modality_mask_suppresses_missing_input() -> None:
    torch.manual_seed(0)
    model = _tiny_model().eval()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    with torch.no_grad():
        out_a = model(
            vil,
            ir069,
            ir107,
            modality_mask=mask,
            reconstruct=False,
            return_aux=True,
        )
        out_b = model(
            vil,
            ir069 + 5.0,
            ir107,
            modality_mask=mask,
            reconstruct=False,
            return_aux=True,
        )
        all_missing = model(
            vil,
            ir069,
            ir107,
            modality_mask=torch.zeros(1, 3),
            reconstruct=False,
            return_aux=True,
        )
    assert torch.allclose(out_a["pred_mean"], out_b["pred_mean"], atol=1e-6)
    assert torch.allclose(
        out_a["modality_weights"][:, :, 1], torch.zeros(1, 13), atol=1e-7
    )
    assert torch.allclose(
        out_a["modality_weights"].sum(dim=-1), torch.ones(1, 13), atol=1e-5
    )
    assert torch.isfinite(all_missing["pred_mean"]).all()
    assert torch.allclose(
        all_missing["modality_weights"], torch.zeros(1, 13, 3), atol=1e-7
    )


def test_gated_fusion_mask_is_amp_compatible() -> None:
    fusion = GatedFusion(channels=4, num_modalities=2)
    features = [torch.randn(1, 4, 2, 3, 3) for _ in range(2)]
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        fused, weights = fusion(
            features, modality_mask=torch.tensor([[1.0, 0.0]])
        )
    assert torch.isfinite(fused).all()
    assert torch.allclose(weights[:, :, 1], torch.zeros(1, 2), atol=1e-6)


def test_gradients_reach_every_component() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    target = torch.rand(1, 12, 1, 32, 32)
    recon_target = torch.rand(1, 13, 1, 32, 32)
    out = model(vil, ir069, ir107)
    loss = (out["pred_mean"] - target).pow(2).mean()
    loss = loss + (out["recon_mean"] - recon_target).pow(2).mean()
    loss.backward()
    for component in ("encoder", "transition", "prior", "posterior", "decoder"):
        grads = [
            p.grad for p in getattr(model, component).parameters() if p.grad is not None
        ]
        assert grads, f"no gradients for {component}"
        assert any(g.abs().sum() > 0 for g in grads), f"zero gradients for {component}"


def test_imagine_does_not_call_observation_encoder() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    state = torch.randn(1, 32, 4, 4)

    def _forbidden(*args, **kwargs):
        raise RuntimeError("observation encoder must not run during imagination")

    model.encoder.forward = _forbidden  # type: ignore[method-assign]
    mean, final_state = model.imagine(state, steps=12)
    assert mean.shape == (1, 12, 1, 32, 32)
    assert final_state.shape == (1, 32, 4, 4)


def test_builder_uses_config() -> None:
    cfg = load_config(ROOT / "configs/base.yaml")
    cfg["model"]["latent_channels"] = 32
    cfg["model"]["encoder_num_res_blocks"] = 1
    model = build_deterministic_model(cfg)
    assert isinstance(model, DeterministicWorldModel)
    assert model.encoder.modalities == ("vil", "ir069", "ir107")
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > 0


def test_a2_gaussian_model_shapes_and_no_kl() -> None:
    torch.manual_seed(0)
    channels = 32
    model = A2GaussianWorldModel(
        encoder=ObservationEncoder(
            modalities=("vil", "ir069", "ir107"),
            latent_channels=channels,
            num_res_blocks=1,
            norm_groups=8,
        ),
        transition=ConvGRU(hidden_channels=channels, input_channels=channels),
        prior=DeterministicPrior(
            latent_channels=channels, num_blocks=1, norm_groups=8
        ),
        posterior=DeterministicPosterior(
            latent_channels=channels,
            obs_channels=channels,
            num_blocks=1,
            norm_groups=8,
        ),
        decoder=Decoder(
            latent_channels=channels,
            out_channels=1,
            norm_groups=8,
            predict_logvar=True,
        ),
        input_frames=13,
        forecast_frames=12,
    )
    vil = torch.randn(1, 1, 13, 32, 32)
    ir069 = torch.randn(1, 1, 13, 32, 32)
    ir107 = torch.randn(1, 1, 13, 32, 32)
    with torch.no_grad():
        a = model(vil, ir069, ir107, sample=False)
        b = model(vil, ir069, ir107, sample=True)
    assert a["pred_mean"].shape == (1, 12, 1, 32, 32)
    assert a["pred_logvar"].shape == a["pred_mean"].shape
    assert a["recon_logvar"].shape == a["recon_mean"].shape
    assert not any(key.startswith("kl_") for key in a)
    assert torch.equal(a["pred_mean"], b["pred_mean"])
    assert torch.equal(a["pred_logvar"], b["pred_logvar"])
    out = model(vil, ir069, ir107, sample=False)
    target = torch.rand(1, 12, 1, 32, 32)
    loss = (out["pred_mean"] - target).pow(2).mean()
    recon_target = vil.permute(0, 2, 1, 3, 4)
    loss = loss + (out["recon_mean"] - recon_target).pow(2).mean()
    loss.backward()
    for component in ("encoder", "transition", "prior", "posterior", "decoder"):
        grads = [
            p.grad
            for p in getattr(model, component).parameters()
            if p.grad is not None
        ]
        assert grads, component
        assert any(g.abs().sum() > 0 for g in grads), component


def test_a2_builder_and_stage_a_loading() -> None:
    cfg = load_config(ROOT / "configs/a2_gaussian.yaml")
    cfg["model"]["latent_channels"] = 32
    cfg["model"]["encoder_num_res_blocks"] = 1
    model = build_world_model(cfg)
    assert isinstance(model, A2GaussianWorldModel)
    # A2 shares the deterministic backbone and adds only decoder logvar heads.
    det = _tiny_model()
    missing = model.load_state_dict(det.state_dict(), strict=False).missing_keys
    assert any("logvar" in key for key in missing)
    assert not any("kl" in key for key in model.state_dict())
