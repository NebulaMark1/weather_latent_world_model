"""Deterministic latent world model (Stage A / Milestone 2)."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

from .conv_gru import ConvGRU
from .decoder import Decoder
from .dynamics import DeterministicPosterior, DeterministicPrior
from .encoder import ObservationEncoder


class DeterministicWorldModel(nn.Module):
    """Observation updates followed by a prior-only autoregressive rollout.

    The Stage A model keeps the same state layout as the planned RSSM
    (``s_t`` deterministic state, ``z_t`` latent state) but replaces Gaussian
    sampling by deterministic prior/posterior mean networks.  This is the
    control condition for the Local/Global Gaussian ablations.
    """

    def __init__(
        self,
        encoder: ObservationEncoder,
        transition: ConvGRU,
        prior: nn.Module,
        posterior: nn.Module,
        decoder: Decoder,
        *,
        input_frames: int = 13,
        forecast_frames: int = 12,
        reconstruction: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.transition = transition
        self.prior = prior
        self.posterior = posterior
        self.decoder = decoder
        self.input_frames = int(input_frames)
        self.forecast_frames = int(forecast_frames)
        self.reconstruction = bool(reconstruction)

    def forward(
        self,
        vil: torch.Tensor,
        ir069: torch.Tensor | None = None,
        ir107: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
        reconstruct: bool | None = None,
    ) -> dict[str, Any]:
        # ``target`` is accepted for interface compatibility and is never used
        # in the forward pass; future observations must not enter the rollout.
        del target
        e, modality_weights = self.encoder(
            vil, ir069, ir107, return_weights=True
        )
        b, c, t, h, w = e.shape
        if t != self.input_frames:
            raise ValueError(
                f"expected {self.input_frames} input frames, got {t}"
            )

        s = self.transition.init_state(e[:, :, 0])
        posterior_z = []
        for step in range(t):
            z_t = self.posterior(s, e[:, :, step])
            s = self.transition(s, z_t)
            posterior_z.append(z_t)
        z_posterior = torch.stack(posterior_z, dim=1)  # [B, T, C, H, W]

        future_z = []
        s_future = s
        for _ in range(self.forecast_frames):
            z_next = self.prior(s_future)
            s_future = self.transition(s_future, z_next)
            future_z.append(z_next)
        z_future = torch.stack(future_z, dim=1)  # [B, F, C, H, W]

        pred_mean = self.decoder.decode_sequence(z_future)
        out: dict[str, Any] = {
            "pred_mean": pred_mean,
            "latent_states": z_posterior,
            "future_latent_states": z_future,
            "final_state": s_future,
        }
        do_reconstruct = self.reconstruction if reconstruct is None else bool(reconstruct)
        if do_reconstruct:
            out["recon_mean"] = self.decoder.decode_sequence(z_posterior)
        if return_aux:
            out["modality_weights"] = modality_weights
            out["encoder_features"] = e
        return out

    def imagine(self, s_prev: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out ``steps`` prior transitions without consulting observations."""
        future_z = []
        s = s_prev
        for _ in range(steps):
            z_next = self.prior(s)
            s = self.transition(s, z_next)
            future_z.append(z_next)
        z_future = torch.stack(future_z, dim=1)
        return self.decoder.decode_sequence(z_future), s


def build_deterministic_model(config: Mapping[str, Any]) -> DeterministicWorldModel:
    """Construct the Stage A model from a loaded YAML config."""
    model = config["model"]
    data = config["data"]
    modalities = tuple(data.get("input_modalities", ("vil", "ir069", "ir107")))
    latent_channels = int(model.get("latent_channels", 128))
    norm_groups = int(model.get("norm_groups", 8))
    in_channels = 2 if model.get("input_mask_channels", False) else 1
    encoder = ObservationEncoder(
        modalities=modalities,
        in_channels=in_channels,
        latent_channels=latent_channels,
        num_res_blocks=int(model.get("encoder_num_res_blocks", 2)),
        norm_groups=norm_groups,
    )
    transition = ConvGRU(
        hidden_channels=latent_channels, input_channels=latent_channels
    )
    prior = DeterministicPrior(
        latent_channels=latent_channels,
        norm_groups=norm_groups,
    )
    posterior = DeterministicPosterior(
        latent_channels=latent_channels,
        obs_channels=latent_channels,
        norm_groups=norm_groups,
    )
    decoder = Decoder(latent_channels=latent_channels, out_channels=1, norm_groups=norm_groups)
    return DeterministicWorldModel(
        encoder=encoder,
        transition=transition,
        prior=prior,
        posterior=posterior,
        decoder=decoder,
        input_frames=int(model.get("input_frames", 13)),
        forecast_frames=int(model.get("forecast_frames", 12)),
        reconstruction=bool(model.get("reconstruction", True)),
    )
