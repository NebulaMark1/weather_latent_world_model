"""Deterministic latent world model (Stage A / Milestone 2)."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

from .conv_gru import ConvGRU
from .decoder import Decoder
from .dynamics import (
    DeterministicPosterior,
    DeterministicPrior,
    LocalGaussianPosterior,
    LocalGaussianPrior,
)
from .encoder import ObservationEncoder
from .gaussian import (
    LOGVAR_MAX,
    LOGVAR_MIN,
    clamp_logvar,
    diagonal_gaussian_kl,
    reparameterize,
)
from .global_factor import (
    GlobalFactorPosterior,
    GlobalFactorPrior,
    LoadingPosterior,
    LoadingPrior,
)
from .hierarchical import hierarchical_gaussian_kl


def _sample_or_mean(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    sample: bool,
    reparameterize: bool,
) -> torch.Tensor:
    """Draw noise consistently, then optionally use the mean.

    When ``sample`` is true, a random draw is always consumed even if
    ``reparameterize`` is false.  This keeps RNG streams aligned across
    sampling/intervention variants that share a base seed.
    """
    if not sample:
        return mu
    eps = torch.randn_like(mu)
    if not reparameterize:
        return mu
    return mu + torch.exp(0.5 * clamp_logvar(logvar)) * eps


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
        modality_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        reconstruct: bool | None = None,
    ) -> dict[str, Any]:
        # ``target`` is accepted for interface compatibility and is never used
        # in the forward pass; future observations must not enter the rollout.
        del target
        e, modality_weights = self.encoder(
            vil,
            ir069,
            ir107,
            modality_mask=modality_mask,
            return_weights=True,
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


class A2GaussianWorldModel(nn.Module):
    """A2: deterministic latent backbone with a Gaussian decoder.

    Prior, posterior and latent transitions are deterministic; only the
    decoder emits a conditional Gaussian distribution.  There is no latent
    KL term.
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
        modality_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        reconstruct: bool | None = None,
        sample: bool = False,
    ) -> dict[str, Any]:
        del target, sample
        e, modality_weights = self.encoder(
            vil,
            ir069,
            ir107,
            modality_mask=modality_mask,
            return_weights=True,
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
        z_posterior = torch.stack(posterior_z, dim=1)
        future_z = []
        s_future = s
        for _ in range(self.forecast_frames):
            z_next = self.prior(s_future)
            s_future = self.transition(s_future, z_next)
            future_z.append(z_next)
        z_future = torch.stack(future_z, dim=1)
        pred_mean, pred_logvar = self.decoder.decode_sequence_gaussian(z_future)
        out: dict[str, Any] = {
            "pred_mean": pred_mean,
            "pred_logvar": pred_logvar,
            "latent_states": z_posterior,
            "future_latent_states": z_future,
            "final_state": s_future,
        }
        do_reconstruct = (
            self.reconstruction if reconstruct is None else bool(reconstruct)
        )
        if do_reconstruct:
            out["recon_mean"], out["recon_logvar"] = (
                self.decoder.decode_sequence_gaussian(z_posterior)
            )
        if return_aux:
            out["modality_weights"] = modality_weights
            out["encoder_features"] = e
        return out

    def imagine(
        self, s_prev: torch.Tensor, steps: int, *, sample: bool = False
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        del sample
        future_z = []
        s = s_prev
        for _ in range(steps):
            z_next = self.prior(s)
            s = self.transition(s, z_next)
            future_z.append(z_next)
        z_future = torch.stack(future_z, dim=1)
        return self.decoder.decode_sequence_gaussian(z_future), s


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


def build_a2_gaussian_model(config: Mapping[str, Any]) -> A2GaussianWorldModel:
    model = config["model"]
    data = config["data"]
    modalities = tuple(data.get("input_modalities", ("vil", "ir069", "ir107")))
    latent_channels = int(model.get("latent_channels", 128))
    norm_groups = int(model.get("norm_groups", 8))
    in_channels = 2 if model.get("input_mask_channels", False) else 1
    logvar_min = float(model.get("logvar_min", LOGVAR_MIN))
    logvar_max = float(model.get("logvar_max", LOGVAR_MAX))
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
    decoder = Decoder(
        latent_channels=latent_channels,
        out_channels=1,
        norm_groups=norm_groups,
        predict_logvar=True,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    return A2GaussianWorldModel(
        encoder=encoder,
        transition=transition,
        prior=prior,
        posterior=posterior,
        decoder=decoder,
        input_frames=int(model.get("input_frames", 13)),
        forecast_frames=int(model.get("forecast_frames", 12)),
        reconstruction=bool(model.get("reconstruction", True)),
    )


class LocalGaussianWorldModel(nn.Module):
    """Local diagonal-Gaussian RSSM (Milestone 3); no global factor yet."""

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
        modality_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        reconstruct: bool | None = None,
        sample: bool = True,
        sample_local: bool = True,
    ) -> dict[str, Any]:
        del target
        e, modality_weights = self.encoder(
            vil,
            ir069,
            ir107,
            modality_mask=modality_mask,
            return_weights=True,
        )
        b, c, t, h, w = e.shape
        if t != self.input_frames:
            raise ValueError(
                f"expected {self.input_frames} input frames, got {t}"
            )

        s = self.transition.init_state(e[:, :, 0])
        posterior_z = []
        kl_per_step = []
        for step in range(t):
            p_mu, p_logvar = self.prior(s)
            q_mu, q_logvar = self.posterior(s, e[:, :, step])
            kl = diagonal_gaussian_kl(q_mu, q_logvar, p_mu, p_logvar)
            kl_per_step.append(kl.sum(dim=(1, 2, 3)))
            z = _sample_or_mean(
                q_mu,
                q_logvar,
                sample=sample,
                reparameterize=sample and sample_local,
            )
            s = self.transition(s, z)
            posterior_z.append(z)
        z_posterior = torch.stack(posterior_z, dim=1)
        kl_steps = torch.stack(kl_per_step, dim=1)  # [B, T]

        future_z = []
        s_future = s
        for _ in range(self.forecast_frames):
            p_mu, p_logvar = self.prior(s_future)
            z = _sample_or_mean(
                p_mu,
                p_logvar,
                sample=sample,
                reparameterize=sample and sample_local,
            )
            s_future = self.transition(s_future, z)
            future_z.append(z)
        z_future = torch.stack(future_z, dim=1)

        pred_mean, pred_logvar = self.decoder.decode_sequence_gaussian(z_future)
        latent_dims = max(1, c * h * w)
        out: dict[str, Any] = {
            "pred_mean": pred_mean,
            "pred_logvar": pred_logvar,
            "latent_states": z_posterior,
            "future_latent_states": z_future,
            "kl_local": kl_steps.mean(dim=1),
            "kl_local_per_step": kl_steps,
            "kl_local_per_dim": kl_steps / float(latent_dims),
            "kl_total": kl_steps.mean(dim=1),
            "kl_total_per_step": kl_steps,
            "kl_total_per_dim": kl_steps / float(latent_dims),
            "final_state": s_future,
        }
        do_reconstruct = self.reconstruction if reconstruct is None else bool(reconstruct)
        if do_reconstruct:
            out["recon_mean"], out["recon_logvar"] = (
                self.decoder.decode_sequence_gaussian(z_posterior)
            )
        if return_aux:
            out["modality_weights"] = modality_weights
            out["encoder_features"] = e
        return out

    def imagine(
        self,
        s_prev: torch.Tensor,
        steps: int,
        *,
        sample: bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        future_z = []
        s = s_prev
        for _ in range(steps):
            mu, logvar = self.prior(s)
            z = reparameterize(mu, logvar) if sample else mu
            s = self.transition(s, z)
            future_z.append(z)
        z_future = torch.stack(future_z, dim=1)
        return self.decoder.decode_sequence_gaussian(z_future), s


class HierarchicalGaussianWorldModel(nn.Module):
    """Conditional low-rank hierarchical Gaussian RSSM (Milestone 4)."""

    def __init__(
        self,
        encoder: ObservationEncoder,
        transition: ConvGRU,
        prior: nn.Module,
        posterior: nn.Module,
        decoder: Decoder,
        global_prior: nn.Module,
        global_posterior: nn.Module,
        loading_prior: nn.Module,
        loading_posterior: nn.Module,
        *,
        global_dim: int = 8,
        input_frames: int = 13,
        forecast_frames: int = 12,
        reconstruction: bool = True,
        use_global_loading: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.transition = transition
        self.prior = prior
        self.posterior = posterior
        self.decoder = decoder
        self.global_prior = global_prior
        self.global_posterior = global_posterior
        self.loading_prior = loading_prior
        self.loading_posterior = loading_posterior
        self.global_dim = int(global_dim)
        self.input_frames = int(input_frames)
        self.forecast_frames = int(forecast_frames)
        self.reconstruction = bool(reconstruction)
        self.use_global_loading = bool(use_global_loading)

    def _zero_loading(self, s_prev: torch.Tensor) -> torch.Tensor:
        return s_prev.new_zeros(
            (
                s_prev.shape[0],
                s_prev.shape[1],
                s_prev.shape[2],
                s_prev.shape[3],
                self.global_dim,
            )
        )

    def forward(
        self,
        vil: torch.Tensor,
        ir069: torch.Tensor | None = None,
        ir107: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
        *,
        modality_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        reconstruct: bool | None = None,
        sample: bool = True,
        sample_global: bool = True,
        sample_local: bool = True,
        global_mean_history: bool = False,
        global_mean_future: bool = False,
    ) -> dict[str, Any]:
        del target
        e, modality_weights = self.encoder(
            vil,
            ir069,
            ir107,
            modality_mask=modality_mask,
            return_weights=True,
        )
        b, c, t, h, w = e.shape
        if t != self.input_frames:
            raise ValueError(
                f"expected {self.input_frames} input frames, got {t}"
            )

        s = self.transition.init_state(e[:, :, 0])
        posterior_z = []
        global_factors = []
        kl_global_steps = []
        kl_local_steps = []
        kl_total_steps = []
        posterior_global_mu = []
        posterior_global_logvar = []
        prior_global_mu = []
        prior_global_logvar = []
        for step in range(t):
            p_mu, p_logvar = self.prior(s)
            q_mu, q_logvar = self.posterior(s, e[:, :, step])
            p_g_mu, p_g_logvar = self.global_prior(s)
            q_g_mu, q_g_logvar = self.global_posterior(s, e[:, :, step])
            if self.use_global_loading:
                p_loading = self.loading_prior(s)
                q_loading = self.loading_posterior(s, e[:, :, step])
            else:
                p_loading = self._zero_loading(s)
                q_loading = p_loading
            kl = hierarchical_gaussian_kl(
                q_mu,
                q_logvar,
                q_loading,
                p_mu,
                p_logvar,
                p_loading,
                q_g_mu,
                q_g_logvar,
                p_g_mu,
                p_g_logvar,
            )
            kl_global_steps.append(kl["kl_global"])
            kl_local_steps.append(kl["kl_local"])
            kl_total_steps.append(kl["kl_total"])
            posterior_global_mu.append(q_g_mu)
            posterior_global_logvar.append(q_g_logvar)
            prior_global_mu.append(p_g_mu)
            prior_global_logvar.append(p_g_logvar)

            g = _sample_or_mean(
                q_g_mu,
                q_g_logvar,
                sample=sample,
                reparameterize=(
                    sample
                    and sample_global
                    and not global_mean_history
                ),
            )
            q_mu_cond = q_mu + torch.einsum("bchwk,bk->bchw", q_loading, g)
            z = _sample_or_mean(
                q_mu_cond,
                q_logvar,
                sample=sample,
                reparameterize=sample and sample_local,
            )
            s = self.transition(s, z)
            posterior_z.append(z)
            global_factors.append(g)
        z_posterior = torch.stack(posterior_z, dim=1)
        global_factor = torch.stack(global_factors, dim=1)
        kl_global_step = torch.stack(kl_global_steps, dim=1)
        kl_local_step = torch.stack(kl_local_steps, dim=1)
        kl_total_step = torch.stack(kl_total_steps, dim=1)

        future_z = []
        future_global = []
        future_global_mu = []
        future_global_logvar = []
        s_future = s
        for _ in range(self.forecast_frames):
            p_g_mu, p_g_logvar = self.global_prior(s_future)
            p_mu, p_logvar = self.prior(s_future)
            if self.use_global_loading:
                p_loading = self.loading_prior(s_future)
            else:
                p_loading = self._zero_loading(s_future)
            g = _sample_or_mean(
                p_g_mu,
                p_g_logvar,
                sample=sample,
                reparameterize=(
                    sample
                    and sample_global
                    and not global_mean_future
                ),
            )
            p_mu_cond = p_mu + torch.einsum(
                "bchwk,bk->bchw", p_loading, g
            )
            z = _sample_or_mean(
                p_mu_cond,
                p_logvar,
                sample=sample,
                reparameterize=sample and sample_local,
            )
            s_future = self.transition(s_future, z)
            future_z.append(z)
            future_global.append(g)
            future_global_mu.append(p_g_mu)
            future_global_logvar.append(p_g_logvar)
        z_future = torch.stack(future_z, dim=1)
        future_global_factor = torch.stack(future_global, dim=1)

        pred_mean, pred_logvar = self.decoder.decode_sequence_gaussian(z_future)
        latent_dims = max(1, c * h * w)
        total_dims = max(1, latent_dims + self.global_dim)
        out: dict[str, Any] = {
            "pred_mean": pred_mean,
            "pred_logvar": pred_logvar,
            "latent_states": z_posterior,
            "future_latent_states": z_future,
            "kl_global": kl_global_step.mean(dim=1),
            "kl_local": kl_local_step.mean(dim=1),
            "kl_total": kl_total_step.mean(dim=1),
            "kl_global_per_step": kl_global_step,
            "kl_local_per_step": kl_local_step,
            "kl_total_per_step": kl_total_step,
            "kl_global_per_dim": kl_global_step / float(self.global_dim),
            "kl_local_per_dim": kl_local_step / float(latent_dims),
            "kl_total_per_dim": kl_total_step / float(total_dims),
            "global_factors": global_factor,
            "future_global_factors": future_global_factor,
            "posterior_global_mu": torch.stack(posterior_global_mu, dim=1),
            "posterior_global_logvar": torch.stack(
                posterior_global_logvar, dim=1
            ),
            "prior_global_mu": torch.stack(prior_global_mu, dim=1),
            "prior_global_logvar": torch.stack(prior_global_logvar, dim=1),
            "future_global_mu": torch.stack(future_global_mu, dim=1),
            "future_global_logvar": torch.stack(future_global_logvar, dim=1),
            "final_state": s_future,
        }
        do_reconstruct = self.reconstruction if reconstruct is None else bool(reconstruct)
        if do_reconstruct:
            out["recon_mean"], out["recon_logvar"] = (
                self.decoder.decode_sequence_gaussian(z_posterior)
            )
        if return_aux:
            out["modality_weights"] = modality_weights
            out["encoder_features"] = e
        return out

    def imagine(
        self,
        s_prev: torch.Tensor,
        steps: int,
        *,
        sample: bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        future_z = []
        s = s_prev
        for _ in range(steps):
            p_g_mu, p_g_logvar = self.global_prior(s)
            p_mu, p_logvar = self.prior(s)
            if self.use_global_loading:
                p_loading = self.loading_prior(s)
            else:
                p_loading = self._zero_loading(s)
            g = reparameterize(p_g_mu, p_g_logvar) if sample else p_g_mu
            p_mu_cond = p_mu + torch.einsum(
                "bchwk,bk->bchw", p_loading, g
            )
            z = reparameterize(p_mu_cond, p_logvar) if sample else p_mu_cond
            s = self.transition(s, z)
            future_z.append(z)
        z_future = torch.stack(future_z, dim=1)
        return self.decoder.decode_sequence_gaussian(z_future), s


def build_local_gaussian_model(config: Mapping[str, Any]) -> LocalGaussianWorldModel:
    model = config["model"]
    data = config["data"]
    modalities = tuple(data.get("input_modalities", ("vil", "ir069", "ir107")))
    latent_channels = int(model.get("latent_channels", 128))
    norm_groups = int(model.get("norm_groups", 8))
    in_channels = 2 if model.get("input_mask_channels", False) else 1
    logvar_min = float(model.get("logvar_min", LOGVAR_MIN))
    logvar_max = float(model.get("logvar_max", LOGVAR_MAX))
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
    prior = LocalGaussianPrior(
        latent_channels=latent_channels,
        norm_groups=norm_groups,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    posterior = LocalGaussianPosterior(
        latent_channels=latent_channels,
        obs_channels=latent_channels,
        norm_groups=norm_groups,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    decoder = Decoder(
        latent_channels=latent_channels,
        out_channels=1,
        norm_groups=norm_groups,
        predict_logvar=True,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    return LocalGaussianWorldModel(
        encoder=encoder,
        transition=transition,
        prior=prior,
        posterior=posterior,
        decoder=decoder,
        input_frames=int(model.get("input_frames", 13)),
        forecast_frames=int(model.get("forecast_frames", 12)),
        reconstruction=bool(model.get("reconstruction", True)),
    )


def build_hierarchical_gaussian_model(
    config: Mapping[str, Any],
) -> HierarchicalGaussianWorldModel:
    model = config["model"]
    data = config["data"]
    modalities = tuple(data.get("input_modalities", ("vil", "ir069", "ir107")))
    latent_channels = int(model.get("latent_channels", 128))
    norm_groups = int(model.get("norm_groups", 8))
    in_channels = 2 if model.get("input_mask_channels", False) else 1
    logvar_min = float(model.get("logvar_min", LOGVAR_MIN))
    logvar_max = float(model.get("logvar_max", LOGVAR_MAX))
    global_dim = int(model.get("global_factor_dim", 8))
    global_hidden = int(
        model.get("global_hidden_channels") or latent_channels
    )
    loading_hidden = int(model.get("loading_hidden_channels", 64))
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
    prior = LocalGaussianPrior(
        latent_channels=latent_channels,
        norm_groups=norm_groups,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    posterior = LocalGaussianPosterior(
        latent_channels=latent_channels,
        obs_channels=latent_channels,
        norm_groups=norm_groups,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    decoder = Decoder(
        latent_channels=latent_channels,
        out_channels=1,
        norm_groups=norm_groups,
        predict_logvar=True,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    global_prior = GlobalFactorPrior(
        latent_channels=latent_channels,
        global_dim=global_dim,
        hidden_channels=global_hidden,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    global_posterior = GlobalFactorPosterior(
        latent_channels=latent_channels,
        obs_channels=latent_channels,
        global_dim=global_dim,
        hidden_channels=global_hidden,
        logvar_min=logvar_min,
        logvar_max=logvar_max,
    )
    loading_prior = LoadingPrior(
        latent_channels=latent_channels,
        global_dim=global_dim,
        hidden_channels=loading_hidden,
        norm_groups=norm_groups,
    )
    loading_posterior = LoadingPosterior(
        latent_channels=latent_channels,
        obs_channels=latent_channels,
        global_dim=global_dim,
        hidden_channels=loading_hidden,
        norm_groups=norm_groups,
    )
    return HierarchicalGaussianWorldModel(
        encoder=encoder,
        transition=transition,
        prior=prior,
        posterior=posterior,
        decoder=decoder,
        global_prior=global_prior,
        global_posterior=global_posterior,
        loading_prior=loading_prior,
        loading_posterior=loading_posterior,
        global_dim=global_dim,
        input_frames=int(model.get("input_frames", 13)),
        forecast_frames=int(model.get("forecast_frames", 12)),
        reconstruction=bool(model.get("reconstruction", True)),
        use_global_loading=bool(model.get("use_global_loading", True)),
    )


def build_world_model(config: Mapping[str, Any]) -> nn.Module:
    """Construct Stage A, B, or C from config."""
    model_cfg = config["model"]
    if model_cfg.get("use_global_gaussian", False):
        if not model_cfg.get("use_local_gaussian", False):
            raise ValueError("global Gaussian requires use_local_gaussian: true")
        return build_hierarchical_gaussian_model(config)
    if model_cfg.get("use_local_gaussian", False):
        return build_local_gaussian_model(config)
    if model_cfg.get("use_a2_gaussian", False):
        return build_a2_gaussian_model(config)
    return build_deterministic_model(config)


def load_stage_a_weights(model: nn.Module, state_dict: Mapping[str, Any]) -> list[str]:
    """Load shared Stage A weights and return newly initialized branch keys."""
    result = model.load_state_dict(dict(state_dict), strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            f"Stage A checkpoint has unexpected keys: {result.unexpected_keys[:8]}"
        )
    return list(result.missing_keys)
