"""
train_cones_DCE.py — Cones DCE (Non-Cartesian, Dual-INR) training with modular library.

Thin Lightning wrapper around:
  - AnatomicINR / CoilINR          (dl_inr.models.models)
  - MRIOperator                    (dl_inr.models.operators)
  - CoordinateGenerator / scatter  (dl_inr.generation)
  - kspace_loss / vicreg_loss      (dl_inr.losses)
  - vis_logging helpers            (dl_inr.utils.vis_logging)

Replaces the monolithic train_INR_cones_im.py (~1300 lines → ~350 lines).
"""

import random
import logging
import argparse
import numpy as np
import os

import torch
import torch.nn.functional as F
import contextlib
import gc

from omegaconf import OmegaConf
from dl_inr.config.config import load_cfg
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch.amp import autocast
from torch.utils.checkpoint import checkpoint
from torch_ema import ExponentialMovingAverage

# --- New library imports ---
from dl_inr.models.models import AnatomicINR, CoilINR
from dl_inr.models.operators import MRIOperator
from dl_inr.utils.generation import CoordinateGenerator, scatter_to_volume, InferenceEngine
from dl_inr.models.losses import (
    kspace_loss,
    freq_balanced_kspace_loss,
    hilo_kspace_loss,
    radial_curriculum_kspace_loss,
    vicreg_loss,
    latent_kl_tv_loss,
)
from dl_inr.utils.vis_logging import (
    log_comparison_images,
    log_coil_grid,
    log_temporal_latents,
    log_video_comparison,
    log_mask_validation,
    log_initial_nufft_videos,
)

from dl_inr.train.grad_cache import _step_grad_cache

# --- Data module (unchanged) ---
from dl_inr.data.INRDataModule import CFLConesModule
from dl_inr.fileio.folder_param import build_save_dir

logging.basicConfig(level=logging.INFO)
py_logger = logging.getLogger(__name__)


# ============================================================================
# Lightning Module
# ============================================================================

class MRReconINR(L.LightningModule):
    """Dual-INR MRI reconstruction for 3D Cones DCE.

    Uses ``AnatomicINR`` for the spatiotemporal image and ``CoilINR``
    for the coil sensitivities. Forward model goes through a stochastic
    sparse scatter + full-res NUFFT pipeline.
    """

    def __init__(self, config, dataModule, outdir, device="cuda"):
        super().__init__()
        self.save_hyperparameters("config")
        self.config = config
        self.dataModule = dataModule
        self.outdir = outdir
        self._device = device

        num_coils = config.MODEL.PARAMETERS.NUM_COILS
        self.fixed_coils = config.MODEL.PARAMETERS.get("FIXED_COILS", False)

        # 1. Anatomic INR (4D: t, z, y, x) → 2 outputs (real/imag)
        n_frames = dataModule.n_frames
        self.model_image = AnatomicINR(config, out_channels=2, num_frames=n_frames)

        # 2. Coil INR (3D: z, y, x) → learned coils
        if not self.fixed_coils:
            self.model_coil = CoilINR(config, num_coils=num_coils)
        else:
            self.model_coil = None

        # 3. NUFFT operator (lazy — setup called per-trajectory)
        self.operator = MRIOperator(mode="nufft", backend="cufinufft")
        self.smaps = None

        # 4. Inference engine (for logging)
        self.engine = InferenceEngine(
            anatomic_model=self.model_image,
            coil_model=self.model_coil,
            chunk_size=2**14,
            device=self._device,
        )

        # 5. EMA
        self.ema = None
        if config.MODEL.get("EMA_FLAG", False):
            decay = config.MODEL.get("EMA_DECAY", 0.995)
            ema_params = list(self.model_image.parameters())
            if self.model_coil is not None:
                ema_params += list(self.model_coil.parameters())
            self.ema = ExponentialMovingAverage(ema_params, decay=decay)
            py_logger.info(f"EMA initialised with decay {decay}")

        # 6. Optional torch.compile
        if config.MODEL.PARAMETERS.get("TORCH_COMPILE", False):
            backend = config.MODEL.PARAMETERS.get("TORCH_COMPILE_BACKEND", "inductor")
            mode = config.MODEL.PARAMETERS.get("TORCH_COMPILE_MODE", "default")
            self.model_image = torch.compile(self.model_image, backend=backend, mode=mode)
            if self.model_coil is not None:
                self.model_coil = torch.compile(self.model_coil, backend=backend, mode=mode)

        # 7. Manual optimization when gradient caching is enabled
        if config.MODEL.PARAMETERS.get("GRADIENT_CACHING", False):
            self.automatic_optimization = False

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(self, coords):
        return self.model_image(coords)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def training_step(self, batch, batch_idx):
        use_grad_cache = self.config.MODEL.PARAMETERS.get("GRADIENT_CACHING", False)
        if use_grad_cache:
            return self._training_step_grad_cache(batch, batch_idx)
            # return _step_grad_cache(batch, self.model_image, self.model_coil, self.operator, self.optimizers, 
            #                         self.config, self.device, self.dataModule.train_ds, self.fixed_coils, False, None, False)
        return self._training_step_stochastic(batch, batch_idx)


    def _get_effective_loss_mode(self):
        """Return the active loss mode, with optional two-stage scheduling.

        Default behavior:
            use MODEL.LOSS_MODE

        Two-stage behavior if enabled:
            Stage 1: use MODEL.TWO_STAGE.STAGE1_LOSS_MODE
            Stage 2: use MODEL.TWO_STAGE.STAGE2_LOSS_MODE
        """
        model_cfg = self.config.MODEL
        base_loss_mode = model_cfg.get("LOSS_MODE", "original").lower()

        two_stage_cfg = model_cfg.get("TWO_STAGE", {})
        enabled = two_stage_cfg.get("ENABLED", False)

        if not enabled:
            if (
                not hasattr(self, "_last_reported_loss_mode")
                or self._last_reported_loss_mode != ("single", base_loss_mode)
            ):
                print(f"[DEBUG] train_cones_DCE LOSS_MODE: {base_loss_mode}")
                self._last_reported_loss_mode = ("single", base_loss_mode)
            return base_loss_mode

        switch_epoch = int(two_stage_cfg.get("SWITCH_EPOCH", 10))
        stage1_mode = two_stage_cfg.get("STAGE1_LOSS_MODE", base_loss_mode).lower()
        stage2_mode = two_stage_cfg.get("STAGE2_LOSS_MODE", "original").lower()

        if self.current_epoch < switch_epoch:
            effective_mode = stage1_mode
            stage_name = "stage1"
        else:
            effective_mode = stage2_mode
            stage_name = "stage2"

        state = (stage_name, effective_mode)
        if not hasattr(self, "_last_reported_loss_mode") or self._last_reported_loss_mode != state:
            print(
                f"[DEBUG] train_cones_DCE two-stage mode: "
                f"epoch={self.current_epoch}, stage={stage_name}, "
                f"loss_mode={effective_mode}, switch_epoch={switch_epoch}"
            )
            self._last_reported_loss_mode = state

        return effective_mode

    def _get_scheduled_hilo_high_weight(self, hilo_cfg) -> float:
        """Schedule the HiLo high-frequency weight over epochs.

        Early training:
            stronger high-frequency term for boundary formation.

        Later training:
            weaker high-frequency term to avoid grain/noise while preserving
            some boundary pressure.
        """
        high_weight_start = float(hilo_cfg.get("HIGH_WEIGHT", 0.06))
        high_weight_final = float(hilo_cfg.get("HIGH_WEIGHT_FINAL", high_weight_start))

        decay_start = int(hilo_cfg.get("HIGH_WEIGHT_DECAY_START", -1))
        decay_end = int(hilo_cfg.get("HIGH_WEIGHT_DECAY_END", decay_start))

        if decay_start < 0 or decay_end <= decay_start:
            return high_weight_start

        epoch = int(self.current_epoch)

        if epoch <= decay_start:
            scheduled_weight = high_weight_start
        elif epoch >= decay_end:
            scheduled_weight = high_weight_final
        else:
            alpha = (epoch - decay_start) / float(decay_end - decay_start)
            scheduled_weight = (
                (1.0 - alpha) * high_weight_start
                + alpha * high_weight_final
            )

        state = ("hilo_high_weight", epoch, round(scheduled_weight, 6))
        if (
            not hasattr(self, "_last_reported_hilo_weight")
            or self._last_reported_hilo_weight != state
        ):
            print(
                f"[DEBUG] scheduled HiLo HIGH_WEIGHT: "
                f"epoch={epoch}, high_weight={scheduled_weight:.6f}"
            )
            self._last_reported_hilo_weight = state

        return scheduled_weight


    # ------------------------------------------------------------------ #
    # Radial Curriculum Learning (RCL)
    # ------------------------------------------------------------------ #
    def _get_radial_curriculum_stage(self):
        """Return the current radial curriculum weights based on epoch."""
        curriculum_cfg = self.config.MODEL.get("RADIAL_CURRICULUM", {})
        stages = curriculum_cfg.get("STAGES", [])

        if len(stages) == 0:
            return {}

        current_epoch = int(self.current_epoch)

        selected_idx = len(stages) - 1
        selected_stage = stages[-1]

        for idx, stage in enumerate(stages):
            end_epoch = int(stage.get("END_EPOCH", 10**9))
            if current_epoch < end_epoch:
                selected_idx = idx
                selected_stage = stage
                break

        state = ("radial_curriculum_stage", selected_idx)

        if (
            not hasattr(self, "_last_reported_radial_curriculum_stage")
            or self._last_reported_radial_curriculum_stage != state
        ):
            print(
                f"[DEBUG] Radial curriculum stage: "
                f"epoch={current_epoch}, stage={selected_idx}, "
                f"weights={{low: {selected_stage.get('LOW_WEIGHT', 1.0)}, "
                f"mid_low: {selected_stage.get('MID_LOW_WEIGHT', 0.0)}, "
                f"mid_high: {selected_stage.get('MID_HIGH_WEIGHT', 0.0)}, "
                f"high: {selected_stage.get('HIGH_WEIGHT', 0.0)}}}"
            )
            self._last_reported_radial_curriculum_stage = state

        return selected_stage

    def _adaptive_profile_from_window(
        self,
        traj_f: torch.Tensor,
        target: torch.Tensor,
        adaptive_cfg,
    ):
        """Build a noise-corrected radial signal-energy histogram.

        The measured energy |y|^2 contains both anatomical signal and noise.
        A robust per-coil outer-k-space noise floor is therefore estimated and
        subtracted before CUT1/CUT2/CUT3 are calculated.

        Energy is used only to choose the frozen radial boundaries. It is not
        used as an inverse-energy multiplier in the reconstruction loss.
        """
        num_bins = int(adaptive_cfg.get("NUM_BINS", 256))
        noise_correction = bool(
            adaptive_cfg.get("NOISE_FLOOR_CORRECTION", True)
        )
        noise_radius_start = float(
            adaptive_cfg.get("NOISE_RADIUS_START", 0.90)
        )
        noise_quantile = float(
            adaptive_cfg.get("NOISE_QUANTILE", 0.50)
        )
        noise_quantile = max(0.0, min(1.0, noise_quantile))

        compression = str(
            adaptive_cfg.get(
                "ENERGY_COMPRESSION",
                "log1p" if adaptive_cfg.get("LOG_COMPRESS", False) else "none",
            )
        ).lower()

        traj = torch.as_tensor(traj_f).detach().cpu().float()
        target = torch.as_tensor(target).detach().cpu()

        if traj.ndim >= 2 and traj.shape[0] in (2, 3):
            radius = torch.linalg.norm(traj, dim=0)
        elif traj.ndim >= 2 and traj.shape[-1] in (2, 3):
            radius = torch.linalg.norm(traj, dim=-1)
        else:
            raise ValueError(
                "Cannot infer k-space coordinate dimension from "
                f"trajectory shape {tuple(traj.shape)}."
            )

        radius = radius.reshape(-1)
        radius = radius / radius.max().clamp_min(1e-8)
        radius = radius.clamp(0.0, 1.0)

        measured_energy = torch.abs(target).float().square()
        if measured_energy.ndim > 1:
            measured_energy = measured_energy.reshape(
                measured_energy.shape[0],
                -1,
            )
        else:
            measured_energy = measured_energy.reshape(1, -1)

        n = min(radius.numel(), measured_energy.shape[-1])
        radius = radius[:n]
        measured_energy = measured_energy[:, :n]

        raw_energy_total = measured_energy.double().sum()

        noise_floors = torch.zeros(
            measured_energy.shape[0],
            dtype=measured_energy.dtype,
        )

        if noise_correction:
            outer_mask = radius >= noise_radius_start

            # Fall back to the outermost 10% of acquired samples if the
            # trajectory does not contain enough samples above the configured
            # normalized radius.
            if int(outer_mask.sum()) < 32:
                outer_count = max(32, int(0.10 * radius.numel()))
                outer_indices = torch.topk(
                    radius,
                    k=min(outer_count, radius.numel()),
                    largest=True,
                ).indices
                outer_energy = measured_energy[:, outer_indices]
            else:
                outer_energy = measured_energy[:, outer_mask]

            if outer_energy.numel() > 0:
                noise_floors = torch.quantile(
                    outer_energy,
                    q=noise_quantile,
                    dim=1,
                )
                measured_energy = (
                    measured_energy - noise_floors[:, None]
                ).clamp_min(0.0)

        # Average the noise-corrected signal energy across coils only after
        # per-coil noise subtraction. This avoids high-gain coils dominating
        # the estimated boundaries.
        signal_energy = measured_energy.mean(dim=0)
        corrected_energy_total = measured_energy.double().sum()

        if compression in ("none", "off", "false"):
            profile_energy = signal_energy
        elif compression in ("sqrt", "square_root"):
            profile_energy = torch.sqrt(signal_energy.clamp_min(0.0))
        elif compression in ("log", "log1p"):
            positive = signal_energy[signal_energy > 0]
            scale = (
                positive.median()
                if positive.numel() > 0
                else signal_energy.new_tensor(1.0)
            ).clamp_min(1e-8)
            profile_energy = torch.log1p(signal_energy / scale)
        else:
            raise ValueError(
                "Unknown ADAPTIVE_BANDS.ENERGY_COMPRESSION="
                f"{compression!r}. Expected none, sqrt, or log1p."
            )

        bin_idx = torch.clamp(
            (radius * (num_bins - 1)).long(),
            min=0,
            max=num_bins - 1,
        )

        energy_sum = torch.zeros(num_bins, dtype=torch.float64)
        sample_count = torch.zeros(num_bins, dtype=torch.float64)
        energy_sum.scatter_add_(
            0,
            bin_idx,
            profile_energy.double(),
        )
        sample_count.scatter_add_(
            0,
            bin_idx,
            torch.ones_like(profile_energy, dtype=torch.float64),
        )

        diagnostics = {
            "raw_energy_total": float(raw_energy_total.item()),
            "corrected_energy_total": float(
                corrected_energy_total.item()
            ),
            "noise_floor_mean": float(
                noise_floors.double().mean().item()
            ),
            "noise_floor_median": float(
                noise_floors.double().median().item()
            ),
            "noise_radius_start": noise_radius_start,
            "num_coils": int(measured_energy.shape[0]),
            "num_samples": int(n),
        }

        return energy_sum, sample_count, diagnostics

    def _cuts_from_adaptive_profile(self, energy_profile, adaptive_cfg):
        """Convert a radial signal-energy profile into frozen cut radii."""
        num_bins = int(adaptive_cfg.get("NUM_BINS", 256))
        smooth_bins = int(adaptive_cfg.get("SMOOTH_BINS", 7))
        min_sep = float(adaptive_cfg.get("MIN_SEPARATION", 0.06))

        q_values = [
            float(q)
            for q in adaptive_cfg.get(
                "CUM_ENERGY_CUTS",
                [0.64, 0.90, 0.98],
            )
        ]
        cut_mins = [
            float(x)
            for x in adaptive_cfg.get(
                "CUT_MINS",
                [0.18, 0.38, 0.60],
            )
        ]
        cut_maxs = [
            float(x)
            for x in adaptive_cfg.get(
                "CUT_MAXS",
                [0.45, 0.64, 0.88],
            )
        ]

        profile = energy_profile.float().clamp_min(0.0)

        if smooth_bins > 1:
            if smooth_bins % 2 == 0:
                smooth_bins += 1
            kernel = torch.ones(
                1,
                1,
                smooth_bins,
                dtype=profile.dtype,
            ) / float(smooth_bins)
            profile = F.conv1d(
                profile.view(1, 1, -1),
                kernel,
                padding=smooth_bins // 2,
            ).view(-1).clamp_min(0.0)

        cdf = torch.cumsum(profile, dim=0)
        if cdf[-1] <= 0:
            raise RuntimeError(
                "Noise-corrected radial profile contains no positive energy."
            )
        cdf = cdf / cdf[-1]

        q_tensor = torch.tensor(q_values, dtype=cdf.dtype)
        cut_indices = torch.searchsorted(
            cdf,
            q_tensor,
        ).clamp(0, num_bins - 1)
        raw_cuts = (
            cut_indices.float() / float(num_bins - 1)
        ).tolist()

        cuts = [
            max(cut_mins[i], min(cut_maxs[i], raw_cuts[i]))
            for i in range(3)
        ]

        cuts[1] = max(cuts[1], cuts[0] + min_sep)
        cuts[2] = max(cuts[2], cuts[1] + min_sep)

        cuts[0] = min(cuts[0], 0.95)
        cuts[1] = min(cuts[1], 0.97)
        cuts[2] = min(cuts[2], 0.99)

        final_cuts = tuple(float(c) for c in cuts)
        raw_cuts = tuple(float(c) for c in raw_cuts)

        band_edges = [0.0, *final_cuts, 1.0]
        band_energy_fractions = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            lo_idx = int(round(lo * (num_bins - 1)))
            hi_idx = int(round(hi * (num_bins - 1)))
            hi_idx = max(lo_idx, min(num_bins - 1, hi_idx))
            band_energy = profile[lo_idx : hi_idx + 1].sum()
            band_energy_fractions.append(
                float((band_energy / profile.sum()).item())
            )

        profile_data = {
            "profile": profile.detach().cpu(),
            "cdf": cdf.detach().cpu(),
            "raw_cuts": raw_cuts,
            "final_cuts": final_cuts,
            "band_energy_fractions": tuple(band_energy_fractions),
        }

        return final_cuts, profile_data

    def _log_adaptive_cuts(
        self,
        cuts,
        source: str,
        diagnostics=None,
        profile_data=None,
    ):
        """Log and save the frozen mathematical boundary diagnostics."""
        py_logger.info(
            "Noise-corrected adaptive energy cuts frozen from %s: "
            "CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
            source,
            cuts[0],
            cuts[1],
            cuts[2],
        )

        log_values = {
            "rcl/band_mode": "adaptive_energy_noise_corrected",
            "rcl/cut1": cuts[0],
            "rcl/cut2": cuts[1],
            "rcl/cut3": cuts[2],
        }

        if diagnostics:
            raw_total = float(diagnostics.get("raw_energy_total", 0.0))
            corrected_total = float(
                diagnostics.get("corrected_energy_total", 0.0)
            )
            retained = corrected_total / max(raw_total, 1e-12)

            py_logger.info(
                "Adaptive energy diagnostics: "
                "noise_floor_mean=%.6e, noise_floor_median=%.6e, "
                "corrected/raw energy=%.4f",
                float(diagnostics.get("noise_floor_mean", 0.0)),
                float(diagnostics.get("noise_floor_median", 0.0)),
                retained,
            )
            log_values.update(
                {
                    "rcl/noise_floor_mean": float(
                        diagnostics.get("noise_floor_mean", 0.0)
                    ),
                    "rcl/noise_floor_median": float(
                        diagnostics.get("noise_floor_median", 0.0)
                    ),
                    "rcl/corrected_energy_fraction": retained,
                }
            )

        if profile_data:
            raw_cuts = profile_data.get("raw_cuts", cuts)
            band_fracs = profile_data.get(
                "band_energy_fractions",
                (0.0, 0.0, 0.0, 0.0),
            )
            py_logger.info(
                "Adaptive raw cuts before safeguards: "
                "CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
                raw_cuts[0],
                raw_cuts[1],
                raw_cuts[2],
            )
            py_logger.info(
                "Signal-energy fractions after final cuts: "
                "low=%.4f, mid_low=%.4f, mid_high=%.4f, high=%.4f",
                *band_fracs,
            )
            log_values.update(
                {
                    "rcl/raw_cut1": raw_cuts[0],
                    "rcl/raw_cut2": raw_cuts[1],
                    "rcl/raw_cut3": raw_cuts[2],
                    "rcl/energy_fraction_low": band_fracs[0],
                    "rcl/energy_fraction_mid_low": band_fracs[1],
                    "rcl/energy_fraction_mid_high": band_fracs[2],
                    "rcl/energy_fraction_high": band_fracs[3],
                }
            )

            try:
                os.makedirs(self.outdir, exist_ok=True)
                np.savez(
                    os.path.join(
                        self.outdir,
                        "adaptive_energy_profile_diagnostics.npz",
                    ),
                    radial_profile=profile_data["profile"].numpy(),
                    cumulative_energy=profile_data["cdf"].numpy(),
                    raw_cuts=np.asarray(raw_cuts, dtype=np.float32),
                    final_cuts=np.asarray(cuts, dtype=np.float32),
                    band_energy_fractions=np.asarray(
                        band_fracs,
                        dtype=np.float32,
                    ),
                    noise_floor_mean=np.float32(
                        diagnostics.get("noise_floor_mean", 0.0)
                        if diagnostics
                        else 0.0
                    ),
                    noise_floor_median=np.float32(
                        diagnostics.get("noise_floor_median", 0.0)
                        if diagnostics
                        else 0.0
                    ),
                )
                py_logger.info(
                    "Saved adaptive boundary diagnostics to %s",
                    os.path.join(
                        self.outdir,
                        "adaptive_energy_profile_diagnostics.npz",
                    ),
                )
            except Exception as exc:
                py_logger.warning(
                    "Could not save adaptive energy diagnostics: %s",
                    exc,
                )

        wandb_exp = self._wandb_experiment
        if wandb_exp is not None:
            wandb_exp.log(
                log_values,
                step=self.global_step,
            )

    def _estimate_adaptive_radial_cuts_from_dataset(
        self,
        curriculum_cfg,
    ):
        """Estimate one deterministic, noise-corrected scan-level profile."""
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})

        if hasattr(self, "_adaptive_radial_cuts"):
            return self._adaptive_radial_cuts

        dataset = self.dataModule.train_ds
        num_windows = max(
            1,
            int(adaptive_cfg.get("ESTIMATION_NUM_WINDOWS", 8)),
        )
        max_coils = max(
            1,
            int(
                adaptive_cfg.get(
                    "ESTIMATION_MAX_COILS",
                    self.config.MODEL.PARAMETERS.NUM_COILS,
                )
            ),
        )
        footprint = float(
            adaptive_cfg.get(
                "ESTIMATION_FOOTPRINT",
                self.config.DATASET.get("FOOTPRINT", 0.02),
            )
        )
        num_bins = int(adaptive_cfg.get("NUM_BINS", 256))

        total_energy = torch.zeros(num_bins, dtype=torch.float64)
        total_count = torch.zeros(num_bins, dtype=torch.float64)
        aggregate = {
            "raw_energy_total": 0.0,
            "corrected_energy_total": 0.0,
            "noise_floor_mean_sum": 0.0,
            "noise_floor_median_sum": 0.0,
            "windows": 0,
        }

        for window_idx in range(num_windows):
            t_center = (window_idx + 0.5) / float(num_windows)
            result = dataset.get_window(t_center, footprint)

            if getattr(dataset, "fat_water", False):
                coords, kspace = result[0][0], result[1][0]
            else:
                coords, kspace = result

            coords = torch.as_tensor(coords)
            kspace = torch.as_tensor(kspace)
            traj = coords[1:]
            kspace = kspace[: min(max_coils, int(kspace.shape[0]))]

            window_energy, window_count, window_diag = (
                self._adaptive_profile_from_window(
                    traj,
                    kspace,
                    adaptive_cfg,
                )
            )
            total_energy += window_energy
            total_count += window_count

            aggregate["raw_energy_total"] += window_diag[
                "raw_energy_total"
            ]
            aggregate["corrected_energy_total"] += window_diag[
                "corrected_energy_total"
            ]
            aggregate["noise_floor_mean_sum"] += window_diag[
                "noise_floor_mean"
            ]
            aggregate["noise_floor_median_sum"] += window_diag[
                "noise_floor_median"
            ]
            aggregate["windows"] += 1

        if total_count.sum() <= 0:
            raise RuntimeError(
                "No k-space samples were available for adaptive cut estimation."
            )

        cuts, profile_data = self._cuts_from_adaptive_profile(
            total_energy,
            adaptive_cfg,
        )

        n_windows = max(1, int(aggregate["windows"]))
        diagnostics = {
            "raw_energy_total": aggregate["raw_energy_total"],
            "corrected_energy_total": aggregate[
                "corrected_energy_total"
            ],
            "noise_floor_mean": aggregate[
                "noise_floor_mean_sum"
            ] / n_windows,
            "noise_floor_median": aggregate[
                "noise_floor_median_sum"
            ] / n_windows,
        }

        self._adaptive_radial_cuts = cuts
        self._log_adaptive_cuts(
            cuts,
            source=(
                f"{num_windows} deterministic temporal windows, "
                f"up to {max_coils} coils"
            ),
            diagnostics=diagnostics,
            profile_data=profile_data,
        )
        return cuts

    def _estimate_adaptive_radial_cuts(
        self,
        traj_f: torch.Tensor,
        target: torch.Tensor,
        curriculum_cfg,
    ):
        """Fallback estimator used only if scan-level initialization failed."""
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})

        if hasattr(self, "_adaptive_radial_cuts"):
            return self._adaptive_radial_cuts

        energy_profile, _, diagnostics = (
            self._adaptive_profile_from_window(
                traj_f,
                target,
                adaptive_cfg,
            )
        )
        cuts, profile_data = self._cuts_from_adaptive_profile(
            energy_profile,
            adaptive_cfg,
        )

        if adaptive_cfg.get("FREEZE_AFTER_ESTIMATE", True):
            self._adaptive_radial_cuts = cuts

        self._log_adaptive_cuts(
            cuts,
            source="first available training window fallback",
            diagnostics=diagnostics,
            profile_data=profile_data,
        )
        return cuts

    # ------------------------------------------------------------------ #
    # K-space loss selector
    # ------------------------------------------------------------------ #

    def _compute_kspace_data_loss(
        self,
        kpreds: torch.Tensor,
        target: torch.Tensor,
        traj_f: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute k-space data-fidelity loss selected by config."""
        loss_mode = self._get_effective_loss_mode()

        if loss_mode in ("original", "kspace", "default"):
            return kspace_loss(
                pred=kpreds,
                target=target,
                loss_type=loss_type,
            )

        if loss_mode in ("freq", "frequency", "freq_balanced", "frequency_balanced"):
            freq_cfg = self.config.MODEL.get("FREQ", {})

            return freq_balanced_kspace_loss(
                pred=kpreds,
                target=target,
                ktraj=traj_f,
                gamma=freq_cfg.get("GAMMA", 0.25),
                floor=freq_cfg.get("FLOOR", 0.4),
                eps=freq_cfg.get("EPS", 1e-3),
                base=freq_cfg.get("BASE", "charbonnier"),
            )

        if loss_mode in ("hilo", "hi_lo", "low_high"):
            hilo_cfg = self.config.MODEL.get("HILO", {})

            return hilo_kspace_loss(
                pred=kpreds,
                target=target,
                ktraj=traj_f,
                loss_type=loss_type,
                low_cut=hilo_cfg.get("LOW_CUT", 0.35),
                transition=hilo_cfg.get("TRANSITION", 0.08),
                high_gamma=hilo_cfg.get("HIGH_GAMMA", 0.25),
                high_floor=hilo_cfg.get("HIGH_FLOOR", 0.4),
                low_weight=hilo_cfg.get("LOW_WEIGHT", 1.0),
                high_weight=self._get_scheduled_hilo_high_weight(hilo_cfg),
                eps=hilo_cfg.get("EPS", 1e-3),
            )

        if loss_mode in ("radial_curriculum", "curriculum", "kspace_curriculum"):
            curriculum_cfg = self.config.MODEL.get("RADIAL_CURRICULUM", {})
            stage_cfg = self._get_radial_curriculum_stage()

            adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})
            if adaptive_cfg.get("ENABLED", False):
                cut1, cut2, cut3 = self._estimate_adaptive_radial_cuts(
                    traj_f=traj_f,
                    target=target,
                    curriculum_cfg=curriculum_cfg,
                )
            else:
                cut1 = curriculum_cfg.get("CUT1", 0.38)
                cut2 = curriculum_cfg.get("CUT2", 0.64)
                cut3 = curriculum_cfg.get("CUT3", 0.88)

            radial_loss, radial_diagnostics = (
                radial_curriculum_kspace_loss(
                    pred=kpreds,
                    target=target,
                    ktraj=traj_f,
                    loss_type=loss_type,
                    cut1=cut1,
                    cut2=cut2,
                    cut3=cut3,
                    transition=curriculum_cfg.get("TRANSITION", 0.08),
                    low_weight=stage_cfg.get("LOW_WEIGHT", 1.0),
                    mid_low_weight=stage_cfg.get("MID_LOW_WEIGHT", 0.0),
                    mid_high_weight=stage_cfg.get("MID_HIGH_WEIGHT", 0.0),
                    high_weight=stage_cfg.get("HIGH_WEIGHT", 0.0),
                    high_gamma=curriculum_cfg.get("HIGH_GAMMA", 1.0),
                    high_floor=curriculum_cfg.get("HIGH_FLOOR", 0.20),
                    low_loss_type=curriculum_cfg.get(
                        "LOW_LOSS_TYPE",
                        loss_type,
                    ),
                    mid_low_loss_type=curriculum_cfg.get(
                        "MID_LOW_LOSS_TYPE",
                        "charbonnier",
                    ),
                    mid_high_loss_type=curriculum_cfg.get(
                        "MID_HIGH_LOSS_TYPE",
                        "charbonnier",
                    ),
                    high_loss_type=curriculum_cfg.get(
                        "HIGH_LOSS_TYPE",
                        "charbonnier",
                    ),
                    normalize_stage_weights=curriculum_cfg.get(
                        "NORMALIZE_STAGE_WEIGHTS",
                        True,
                    ),
                    band_normalization=curriculum_cfg.get(
                        "BAND_NORMALIZATION",
                        "historical_per_band",
                    ),
                    eps=curriculum_cfg.get("EPS", 1e-3),
                    return_components=True,
                )
            )
            self._latest_radial_diagnostics = {
                key: value.detach()
                for key, value in radial_diagnostics.items()
            }
            return radial_loss

        raise ValueError(
            f"Unknown MODEL.LOSS_MODE={loss_mode!r}. "
            f"Expected 'original', 'freq', 'hilo', or 'radial_curriculum'."
        )

    # ------------------------------------------------------------------ #
    # Spatial curvature regularization
    # ------------------------------------------------------------------ #

    def _compute_spatial_curvature_loss(
        self,
        coords_stoch: torch.Tensor,
        p_img: torch.Tensor,
        full_im_size,
    ) -> torch.Tensor:
        """Second-order spatial smoothness regularization.

        This is intentionally optional and can be delayed until later epochs.

        Purpose:
            - suppress local INR oscillations / grain
            - avoid blurring early anatomy formation
            - preserve boundaries better than first-order TV

        Config:
            MODEL.PARAMETERS.SPATIAL_CURV_WEIGHT
            MODEL.PARAMETERS.SPATIAL_CURV_START_EPOCH
            MODEL.PARAMETERS.SPATIAL_CURV_POINTS
            MODEL.PARAMETERS.SPATIAL_CURV_EPS
        """
        weight = self.config.MODEL.PARAMETERS.get("SPATIAL_CURV_WEIGHT", 0.0)
        start_epoch = self.config.MODEL.PARAMETERS.get("SPATIAL_CURV_START_EPOCH", 0)

        if self.current_epoch < start_epoch:
            return torch.tensor(0.0, device=self.device)

        if weight <= 0:
            return torch.tensor(0.0, device=self.device)

        n_points = self.config.MODEL.PARAMETERS.get("SPATIAL_CURV_POINTS", 2048)
        eps = self.config.MODEL.PARAMETERS.get("SPATIAL_CURV_EPS", 1e-3)

        num_available = coords_stoch.shape[0]
        n_points = min(n_points, num_available)

        point_ind = torch.randperm(num_available, device=self.device)[:n_points]

        coords_center = coords_stoch[point_ind].detach()
        img_center = p_img[point_ind].to(torch.float32)

        spatial_coords = coords_stoch[:, 1:4].detach()
        spatial_min = spatial_coords.amin(dim=0)
        spatial_max = spatial_coords.amax(dim=0)

        im_size_tensor = torch.tensor(
            full_im_size,
            device=self.device,
            dtype=coords_center.dtype,
        )

        delta = (spatial_max - spatial_min) / (im_size_tensor - 1.0)
        delta = torch.clamp(delta, min=1e-6)

        total_curv = torch.tensor(0.0, device=self.device)

        for dim in range(3):
            coords_plus = coords_center.clone()
            coords_minus = coords_center.clone()

            coords_plus[:, 1 + dim] = torch.clamp(
                coords_plus[:, 1 + dim] + delta[dim],
                spatial_min[dim],
                spatial_max[dim],
            )

            coords_minus[:, 1 + dim] = torch.clamp(
                coords_minus[:, 1 + dim] - delta[dim],
                spatial_min[dim],
                spatial_max[dim],
            )

            with autocast(device_type="cuda", enabled=True):
                img_plus = self.model_image(coords_plus).to(torch.float32)
                img_minus = self.model_image(coords_minus).to(torch.float32)

            second_diff = img_plus - 2.0 * img_center + img_minus

            curv_dim = torch.sqrt(
                torch.sum(second_diff ** 2, dim=-1) + eps ** 2
            ).mean()

            total_curv = total_curv + curv_dim

        return weight * total_curv / 3.0

    # ------------------------------------------------------------------ #
    # Stochastic sampling training step (original)
    # ------------------------------------------------------------------ #

    def _training_step_stochastic(self, batch, batch_idx):
        # Manual optimization support (needed when GRADIENT_CACHING is set,
        # since automatic_optimization is module-level)
        manual = not self.automatic_optimization
        if manual:
            opt = self.optimizers()
            opt.zero_grad()

        traj_list, kdata_list, t_centers, t_vicreg = batch
        num_windows = len(traj_list)

        coils_per_step = self.config.MODEL.PARAMETERS.get("coils_per_step", 4)
        num_coils = self.config.MODEL.PARAMETERS.NUM_COILS
        coil_ind = torch.randperm(num_coils)[:coils_per_step]

        full_im_size = self.dataModule.train_ds.im_size
        mask_indices = self.dataModule.train_ds.mask_indices
        # sampling_factor = self.config.MODEL.PARAMETERS.get("sampling_factor", 4)
                
        base_sampling_factor = self.config.MODEL.PARAMETERS.get("sampling_factor", 4)

        sampling_factor_start = self.config.MODEL.PARAMETERS.get(
            "SAMPLING_FACTOR_START",
            base_sampling_factor,
        )
        sampling_factor_final = self.config.MODEL.PARAMETERS.get(
            "SAMPLING_FACTOR_FINAL",
            sampling_factor_start,
        )
        sampling_factor_switch_epoch = self.config.MODEL.PARAMETERS.get(
            "SAMPLING_FACTOR_SWITCH_EPOCH",
            -1,
        )

        if sampling_factor_switch_epoch >= 0 and self.current_epoch >= sampling_factor_switch_epoch:
            sampling_factor = sampling_factor_final
        else:
            sampling_factor = sampling_factor_start

        if not hasattr(self, "_last_reported_sampling_factor") or self._last_reported_sampling_factor != sampling_factor:
            print(
                f"[DEBUG] sampling_factor schedule: "
                f"epoch={self.current_epoch}, sampling_factor={sampling_factor}"
            )
            self._last_reported_sampling_factor = sampling_factor
        loss_type = self.config.MODEL.get("LOSS_TYPE", "l1")
        keep_prob = self.config.MODEL.PARAMETERS.get("STOCHASTIC_MASK_PROB", 0.7)

        total_kspace_loss = 0.0
        total_spatial_curv_loss = torch.tensor(0.0, device=self.device)

        for i in range(num_windows):
            traj_f = traj_list[i][1:4]
            kdata_f = kdata_list[i]
            t_c = t_centers[i]

            # --- Stochastic mask sampling (library) ---
            coords_stoch, indices = CoordinateGenerator.stochastic_mask(
                im_size=full_im_size, mask_indices=mask_indices,
                sampling_factor=sampling_factor,
                t_val=t_c.item(), device=self.device,
            )
            num_points = coords_stoch.shape[0]

            with autocast(device_type="cuda", enabled=True):
                # Image INR
                p_img = checkpoint(self.model_image, coords_stoch, use_reentrant=False)

                loss_spatial_curv_window = self._compute_spatial_curvature_loss(
                    coords_stoch=coords_stoch,
                    p_img=p_img,
                    full_im_size=full_im_size,
                )
                total_spatial_curv_loss = total_spatial_curv_loss + loss_spatial_curv_window

                p_img_complex = torch.view_as_complex(p_img.to(torch.float32))

                # Coil INR / fixed smaps
                if self.fixed_coils:
                    if self.smaps is None:
                        self.smaps = self.dataModule.train_ds.smaps.to(self.device)
                    z_idx, y_idx, x_idx = indices[:, 0], indices[:, 1], indices[:, 2]
                    coils_sampled = self.smaps[coil_ind, z_idx, y_idx, x_idx]
                else:
                    p_coil = checkpoint(
                        self.model_coil, coords_stoch[:, 1:4], coil_ind,
                        use_reentrant=False,
                    )
                    coils_sampled = torch.view_as_complex(
                        p_coil.to(torch.float32)
                    ).permute(1, 0)

                # Multi-coil product
                products = p_img_complex.unsqueeze(0) * coils_sampled

                # Independent stochastic masking per coil
                if self.training and keep_prob < 1.0:
                    mask = (
                        torch.rand((coils_per_step, num_points), device=self.device)
                        < keep_prob
                    ).float()
                    products = products * mask

                # Scatter into dense buffer (library)
                buffer = scatter_to_volume(products, indices, full_im_size)

                # Full-res NUFFT
                self.operator.setup(traj_f, im_size=full_im_size, n_coils=coils_per_step)
                kpreds = self.operator.forward_op(buffer)
                if kpreds.ndim == 3:
                    kpreds = kpreds.squeeze(0)

                total_kspace_loss += self._compute_kspace_data_loss(
                    kpreds=kpreds,
                    target=kdata_f[coil_ind],
                    traj_f=traj_f,
                    loss_type=loss_type,
                )

        loss_kspace = total_kspace_loss / num_windows
        loss_spatial_curv = total_spatial_curv_loss / num_windows

        # --- VICReg temporal regularisation (library) ---
        # --- Temporal regularization for VICReg + Latent method found in Feng Paper (library) ---
        # loss_vicreg = self._compute_vicreg(t_vicreg)
        # loss_latent_kl_tv = self._compute_latent_kl_tv(t_vicreg)

        # total_loss = loss_kspace + loss_vicreg + loss_latent_kl_tv

        # if manual:
        #     self.manual_backward(total_loss)
        #     opt.step()
        #     sch = self.lr_schedulers()
        #     if sch is not None:
        #         sch.step()

        #         self.log_dict(
        #             {
        #                 "loss/train_total": total_loss,
        #                 "loss/train_kspace": loss_kspace,
        #                 "loss/vicreg": loss_vicreg,
        #                 "lr": self.optimizers().param_groups[0]["lr"],
        #             },
        #             prog_bar=True, on_step=True, on_epoch=True,
        #         )
        #         return total_loss if not manual else None

        # --- Temporal regularization ---
        loss_vicreg = self._compute_vicreg(t_vicreg)
        loss_latent_kl_tv = self._compute_latent_kl_tv(t_vicreg)

        total_loss = loss_kspace + loss_vicreg + loss_latent_kl_tv + loss_spatial_curv

        # Manual optimization path, only used when GRADIENT_CACHING=True.
        if manual:
            self.manual_backward(total_loss)
            opt.step()
            sch = self.lr_schedulers()
            if sch is not None:
                sch.step()

        train_metrics = {
            "loss/train_total": total_loss,
            "loss/train_kspace": loss_kspace,
            "loss/vicreg": loss_vicreg,
            "loss/latent_kl_tv": loss_latent_kl_tv,
            "loss/spatial_curv": loss_spatial_curv.detach(),
            "lr": self.optimizers().param_groups[0]["lr"],
        }
        if hasattr(self, "_latest_radial_diagnostics"):
            train_metrics.update(
                {
                    f"rcl/{key}": value
                    for key, value in
                    self._latest_radial_diagnostics.items()
                }
            )

        self.log_dict(
            train_metrics,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )

        return None if manual else total_loss
    # ------------------------------------------------------------------ #
    # Gradient caching training step (SigLIP-style)
    # ------------------------------------------------------------------ #

    def _get_coarse_coils(self, full_im_size, coil_ind, with_grad=False):
        """Query CoilINR on a coarse grid and trilinear-upsample to full resolution.

        Returns:
            ``[C_sub, Z, Y, X]`` complex coil sensitivity maps at full resolution.
        """
        coarse_ratio = self.config.MODEL.PARAMETERS.get("coarse_ratio", 4)
        Z, Y, X = full_im_size

        coarse_coords, _ = CoordinateGenerator.mesh_grid(
            full_im_size, subsample_factor=coarse_ratio, device=self.device,
        )
        coarse_size = tuple(s // coarse_ratio for s in full_im_size)

        chunk_sz = 2 ** 17
        total_pts = coarse_coords.shape[0]
        n_coils_sub = coil_ind.shape[0]

        def _run_chunks():
            coil_chunks = []
            with autocast(device_type="cuda", enabled=True):
                for ci in range(0, total_pts, chunk_sz):
                    chunk_out = self.model_coil(
                        coarse_coords[ci:ci + chunk_sz], coil_ind
                    ).to(torch.float32)
                    coil_chunks.append(chunk_out)
            return torch.cat(coil_chunks, dim=0)

        if with_grad:
            coil_buf = _run_chunks()
        else:
            with torch.no_grad():
                coil_buf = _run_chunks()

        coil_vol = coil_buf.view(*coarse_size, n_coils_sub, 2)
        coil_vol = coil_vol.permute(3, 4, 0, 1, 2)  # [C, 2, Zc, Yc, Xc]

        coil_vol_full = F.interpolate(
            coil_vol.float(), size=(Z, Y, X), mode="trilinear", align_corners=True
        )

        coil_maps = torch.view_as_complex(
            coil_vol_full.permute(0, 2, 3, 4, 1).contiguous()
        )
        return coil_maps

    def _training_step_grad_cache(self, batch, batch_idx):
        """SigLIP-style gradient caching training step (5-step Split Backprop)."""
        opt = self.optimizers()
        opt.zero_grad(set_to_none=True)

        traj_list, kdata_list, t_centers, t_vicreg = batch
        num_windows = len(traj_list)

        coils_per_step = self.config.MODEL.PARAMETERS.get("coils_per_step", 4)
        num_coils = self.config.MODEL.PARAMETERS.NUM_COILS
        coil_ind = torch.randperm(num_coils, device=self.device)[:coils_per_step]

        full_im_size = self.dataModule.train_ds.im_size
        Z, Y, X = full_im_size
        mask_indices = self.dataModule.train_ds.mask_indices
        num_chunks = self.config.MODEL.PARAMETERS.get("GC_NUM_CHUNKS", 4)
        loss_type = self.config.MODEL.get("LOSS_TYPE", "l1")
        gc_coil_chunk_size = self.config.MODEL.PARAMETERS.get("GC_COIL_CHUNK_SIZE", 4)

        # --- Setup coils (once per step) ---
        if self.fixed_coils:
            if self.smaps is None:
                self.smaps = self.dataModule.train_ds.smaps.to(self.device)
            coil_maps_static = self.smaps[coil_ind]
        else:
            coil_maps_static = self._get_coarse_coils(full_im_size, coil_ind, with_grad=False)

        # Step B: Initialize Leaf Tensor Gradients properly at START of step
        coil_leaf = coil_maps_static.detach().requires_grad_(True)
        coil_leaf.grad = None

        loss_kspace_log = torch.tensor(0.0, device=self.device)

        for i in range(num_windows):
            traj_f = traj_list[i][1:4]
            kdata_f = kdata_list[i]
            t_c = t_centers[i]

            # ---- Step A: Static 4D Generation (No-grad forward pass) ----
            all_coords = []
            all_indices = []
            all_outputs = []

            with torch.no_grad():
                for coords_chunk, idx_chunk in CoordinateGenerator.chunked_mask(
                    im_size=full_im_size, mask_indices=mask_indices,
                    num_chunks=num_chunks, t_val=t_c.item(), device=self.device,
                ):
                    with autocast(device_type="cuda", enabled=True):
                        out = self.model_image(coords_chunk)
                    all_coords.append(coords_chunk)
                    all_indices.append(idx_chunk)
                    all_outputs.append(out.to(torch.float32)) # Use float32 for caching to avoid precision loss

            cached_indices = torch.cat(all_indices, dim=0)
            cached_output_static = torch.cat(all_outputs, dim=0)
            
            # Step B: Leaf Tensors Creation
            img_leaf = cached_output_static.to(torch.float32).detach().requires_grad_(True)
            img_leaf.grad = None

            # p_img_complex = torch.view_as_complex(img_leaf[:, :2].contiguous())

            z_idx = cached_indices[:, 0]
            y_idx = cached_indices[:, 1]
            x_idx = cached_indices[:, 2]
            coils_at_pts = coil_leaf[:, z_idx, y_idx, x_idx]
            flat_idx = z_idx * (Y * X) + y_idx * X + x_idx
            
            loss_window_log = 0.0

            # ---- Step C: Chunked Coil Loop (VRAM "Trash" Loop) ----
            for c_start in range(0, coils_per_step, gc_coil_chunk_size):
                c_end = min(c_start + gc_coil_chunk_size, coils_per_step)
                c_chunk_size = c_end - c_start
                
                # products = p_img_complex.unsqueeze(0) * coils_at_pts[c_start:c_end]
                
                p_img_complex = torch.view_as_complex(img_leaf[:, :2].contiguous())
                # Grab only the coil maps for this chunk
                chunk_coils = coil_leaf[c_start:c_end, z_idx, y_idx, x_idx]
                chunked_products = p_img_complex.unsqueeze(0) * chunk_coils

                buffer = torch.zeros(
                    (c_chunk_size, Z * Y * X),
                    dtype=chunked_products.dtype, device=self.device,
                )
                buffer.scatter_(1, flat_idx.unsqueeze(0).expand(c_chunk_size, -1), chunked_products)
                buffer = buffer.view(c_chunk_size, Z, Y, X)

                self.operator.setup(traj_f, im_size=full_im_size, n_coils=c_chunk_size)
                kpreds = self.operator.forward_op(buffer)
                if kpreds.ndim == 3:
                    kpreds = kpreds.squeeze(0)

                loss_chunk = self._compute_kspace_data_loss(
                    kpreds=kpreds,
                    target=kdata_f[coil_ind[c_start:c_end]],
                    traj_f=traj_f,
                    loss_type=loss_type,
                )
                
                # Backpropagate through NUFFT/signal model into leaf tensors
                loss_chunk.backward()
                loss_window_log += loss_chunk.detach()

            # Diagnostic: Check if img_leaf received gradients
            if img_leaf.grad is None or torch.max(torch.abs(img_leaf.grad)) == 0:
                print(f"WARNING: img_leaf.grad is ZERO/None for window {i}!")
            
            loss_kspace_log = loss_kspace_log + loss_window_log

            # Step D: The Triple Handshake (The Re-run)
            offset = 0
            
            # Normalize gradients by num_windows so the step size is correct
            output_grad = (img_leaf.grad.detach() / num_windows).to(torch.float32)

            with torch.enable_grad():
                for coords_chunk, _ in CoordinateGenerator.chunked_mask(
                    im_size=full_im_size, mask_indices=mask_indices,
                    num_chunks=num_chunks, t_val=t_c.item(), device=self.device,
                ):
                    chunk_len = coords_chunk.shape[0]
                    grad_chunk = output_grad[offset:offset + chunk_len]
    
                    with autocast(device_type="cuda", enabled=True):
                        # Temporal Latent is re-sampled here implicitly inside self.model_image
                        out_chunk = self.model_image(coords_chunk)
    
                    # Handshake Identity Test: Verify out_chunk matches cached_output_static
                    with torch.no_grad():
                        chunk_static = cached_output_static[offset:offset + chunk_len].to(out_chunk.device)
                        if not torch.allclose(out_chunk.float(), chunk_static.float(), atol=1e-3, rtol=1e-3):
                            diff = torch.abs(out_chunk.float() - chunk_static.float()).max().item()
                            print(f"CRITICAL: Handshake Identity Test failed! Max diff: {diff:.2e}")
                    
                    out_chunk_f32 = out_chunk.to(torch.float32)
                    torch.autograd.backward(out_chunk_f32, grad_tensors=grad_chunk)
                    offset += chunk_len

            # # Diagnostic: Check if we actually have gradients to pass back
            # offset = 0
            # if img_leaf.grad is None:
            #     print("CRITICAL: img_leaf.grad is None before Handshake!")
                
            # output_grad = img_leaf.grad.detach().clone() 

            # for coords_chunk, _ in CoordinateGenerator.chunked_mask(
            #     im_size=full_im_size, mask_indices=mask_indices,
            #     num_chunks=num_chunks, t_val=t_c.item(), device=self.device,
            # ):
            #     chunk_len = coords_chunk.shape[0]
            #     grad_chunk = output_grad[offset:offset + chunk_len]

            #     # Use the SAME precision as your MLP weights (likely Float32 or via Autocast)
            #     with autocast(device_type="cuda", enabled=True):
            #         # Ensure model_image receives the EXACT same t_c as Step A
            #         out_chunk = self.model_image(coords_chunk) 

            #     # The Handshake: 
            #     # Directly use the output_grad as the 'upstream' gradient
            #     torch.autograd.backward(out_chunk, grad_tensors=grad_chunk)
            #     offset += chunk_len
                
        # Coil INR Handshake (outside window loop, since coils are static over time)
        if not self.fixed_coils and coil_leaf.grad is not None:
            coil_grad = coil_leaf.grad.detach().clone().to(torch.complex64)
            # Re-run Coil MLP with gradients enabled
            coil_maps_active = self._get_coarse_coils(full_im_size, coil_ind, with_grad=True)
            torch.autograd.backward(coil_maps_active, grad_tensors=coil_grad)

        loss_kspace = loss_kspace_log / num_windows

        # --- VICReg temporal regularisation ---
        # loss_vicreg = self._compute_vicreg(t_vicreg)
        # if loss_vicreg.requires_grad:
        #     self.manual_backward(loss_vicreg)

        # --- Temporal regularization ---
        loss_vicreg = self._compute_vicreg(t_vicreg)
        loss_latent_kl_tv = self._compute_latent_kl_tv(t_vicreg)

        loss_temporal_reg = loss_vicreg + loss_latent_kl_tv

        if loss_temporal_reg.requires_grad:
            self.manual_backward(loss_temporal_reg)

        # Check a specific layer in your Image INR
        first_param = next(self.model_image.parameters())
        if first_param.grad is not None:
            print(f"DEBUG: Image INR Grad Max: {first_param.grad.max().item():.2e}")
        else:
            print("DEBUG: Image INR Grad is NONE!")

        # ---- Step E: Optimizer step ----
        opt.step()
        sch = self.lr_schedulers()
        if sch is not None:
            sch.step()

        # total_loss = loss_kspace + loss_vicreg.detach()
        total_loss = loss_kspace + loss_temporal_reg.detach()

        # self.log_dict(
        #     {
        #         "loss/train_total": total_loss,
        #         "loss/train_kspace": loss_kspace,
        #         "loss/vicreg": loss_vicreg.detach(),
        #         "lr": opt.param_groups[0]["lr"],
        #     },
        #     prog_bar=True, on_step=True, on_epoch=True,
        # )

        self.log_dict(
            {
                "loss/train_total": total_loss,
                "loss/train_kspace": loss_kspace,
                "loss/vicreg": loss_vicreg.detach(),
                "loss/latent_kl_tv": loss_latent_kl_tv.detach(),
                "lr": opt.param_groups[0]["lr"],
            },
            prog_bar=True, on_step=True, on_epoch=True,
        )

    
    # ------------------------------------------------------------------ #
    # VICReg helper (shared)
    # ------------------------------------------------------------------ #

    def _compute_vicreg(self, t_vicreg):
        """Compute VICReg temporal regularisation loss."""
        loss_vicreg = torch.tensor(0.0, device=self.device)
        if len(t_vicreg) > 1:
            vicreg_mode = self.config.MODEL.PARAMETERS.get(
                "VICREG_TEMPORAL_FORWARD_MODE", "forward_temporal"
            )
            if vicreg_mode == "dummy_coord":
                dummy = torch.zeros((len(t_vicreg), 4), device=self.device)
                dummy[:, 0] = t_vicreg
                _, z_batch = self.model_image(dummy, return_latents=True)
            else:
                z_batch = self.model_image.forward_temporal(t_vicreg)

            dt = (t_vicreg[1] - t_vicreg[0]).item() if len(t_vicreg) > 1 else 1.0
            loss_vicreg = vicreg_loss(
                z_batch,
                var_weight=self.config.MODEL.PARAMETERS.get("VICREG_VAR_WEIGHT", 1.0),
                cov_weight=self.config.MODEL.PARAMETERS.get("VICREG_COV_WEIGHT", 0.1),
                tv_weight=self.config.MODEL.PARAMETERS.get("VICREG_TV_WEIGHT", 0.0),
                dt=dt,
            )
        return loss_vicreg
    
    def _compute_latent_kl_tv(self, t_vicreg):
        """Compute KL + temporal-TV regularization for learned latent temporal mode."""
        loss_latent = torch.tensor(0.0, device=self.device)

        mode = self.config.MODEL.PARAMETERS.get("TEMPORAL_MODE", "fourier")

        if mode != "learned_latent_cat":
            return loss_latent

        if len(t_vicreg) <= 1:
            return loss_latent

        t = t_vicreg
        if t.ndim == 1:
            t = t.unsqueeze(-1)

        t_idx = (t * (self.model_image.num_frames - 1)).round().long()
        t_idx = t_idx.clamp(0, self.model_image.num_frames - 1).squeeze(-1)

        mu = self.model_image.temporal_mu(t_idx)
        logvar = self.model_image.temporal_logvar(t_idx)

        dt = (t_vicreg[1] - t_vicreg[0]).item() if len(t_vicreg) > 1 else 1.0

        loss_latent = latent_kl_tv_loss(
            mu=mu,
            logvar=logvar,
            kl_weight=self.config.MODEL.PARAMETERS.get("LATENT_KL_WEIGHT", 1e-4),
            tv_weight=self.config.MODEL.PARAMETERS.get("LATENT_TV_WEIGHT", 1e-3),
            dt=dt,
        )

        return loss_latent
    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #

    @property
    def _wandb_experiment(self):
        """Return the W&B run object, or None if not using WandbLogger."""
        if isinstance(self.logger, WandbLogger):
            return self.logger.experiment
        return None

    def on_train_start(self):
        if self.ema is not None:
            self.ema.to(self.device)

        # Fixed-boundary experiments bypass adaptive energy estimation.
        curriculum_cfg = self.config.MODEL.get(
            "RADIAL_CURRICULUM",
            {},
        )
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})

        if bool(adaptive_cfg.get("ENABLED", False)):
            raise RuntimeError(
                "Experiment C is a fixed-boundary run, but "
                "ADAPTIVE_BANDS.ENABLED is true."
            )

        cut1 = float(curriculum_cfg.get("CUT1", 0.38))
        cut2 = float(curriculum_cfg.get("CUT2", 0.64))
        cut3 = float(curriculum_cfg.get("CUT3", 0.88))

        if not (0.0 <= cut1 < cut2 < cut3 <= 1.0):
            raise ValueError(
                "Fixed radial cuts must satisfy "
                f"0 <= CUT1 < CUT2 < CUT3 <= 1, but got "
                f"CUT1={cut1}, CUT2={cut2}, CUT3={cut3}."
            )

        self._fixed_radial_cuts = (cut1, cut2, cut3)

        py_logger.info(
            "Using fixed radial boundaries for Experiment C: "
            "CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
            cut1,
            cut2,
            cut3,
        )

        wandb_exp = self._wandb_experiment
        if wandb_exp is None:
            return

        try:
            wandb_exp.log(
                {
                    "rcl/band_mode": "fixed",
                    "rcl/cut1": cut1,
                    "rcl/cut2": cut2,
                    "rcl/cut3": cut3,
                },
                step=0,
            )
            wandb_exp.summary["rcl/band_mode"] = "fixed"
            wandb_exp.summary["rcl/cut1"] = cut1
            wandb_exp.summary["rcl/cut2"] = cut2
            wandb_exp.summary["rcl/cut3"] = cut3
        except Exception as exc:
            py_logger.warning(
                "Could not log fixed radial cuts to W&B: %s",
                exc,
            )

        if (
            hasattr(self.dataModule.train_ds, "scout_mag_cache")
            and hasattr(self.dataModule.train_ds, "scout_mask_cache")
        ):
            log_mask_validation(
                wandb_exp,
                self.dataModule.train_ds.scout_mag_cache,
                self.dataModule.train_ds.scout_mask_cache,
            )

        if bool(
            self.config.LOGGER.get(
                "LOG_INITIAL_NUFFT_VIDEOS",
                False,
            )
        ):
            log_initial_nufft_videos(
                wandb_exp,
                self.dataModule.train_ds,
                self.device,
                self.config,
            )
        else:
            py_logger.info(
                "Skipping initial NUFFT videos because "
                "LOGGER.LOG_INITIAL_NUFFT_VIDEOS is false."
            )

        gc.collect()
        torch.cuda.empty_cache()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema is not None:
            self.ema.update()

    def on_train_epoch_end(self):
        """Log W&B visualizations at the requested completed epochs."""
        log_interval = int(
            self.config.LOGGER.get(
                "LOG_PREDICTION_EVERY_N_EPOCHS",
                5,
            )
        )

        completed_epoch = int(self.current_epoch) + 1

        log_final_prediction = bool(
            self.config.LOGGER.get("LOG_FINAL_PREDICTION", True)
        )

        should_log = (
            completed_epoch % log_interval == 0
            or (
                log_final_prediction
                and completed_epoch == int(self.trainer.max_epochs)
            )
        )

        if not should_log:
            return

        t_idx = self.dataModule.train_ds.n_frames // 2

        if self.ema is not None:
            with self.ema.average_parameters():
                self._log_epoch(t_idx)
        else:
            self._log_epoch(t_idx)

    def _log_epoch(self, t_idx):
        """Generate memory-safe W&B comparison images.

        Full-volume prediction and adjoint reconstruction are performed
        sequentially, moved to CPU immediately, and cleaned up before the
        next GPU-heavy operation. The number of coils used only for the W&B
        adjoint reference is capped independently of the training coil count.
        """
        wandb_exp = self._wandb_experiment
        if wandb_exp is None:
            return

        self.engine.device = self.device
        full_im_size = self.dataModule.train_ds.im_size
        Z, _, _ = full_im_size
        t_val = t_idx / max(self.dataModule.train_ds.n_frames - 1, 1)
        flip_y = self.config.LOGGER.get(
            "FLIP_Y", self.config.LOGGER.get("flip_y", False)
        )
        flip_x = self.config.LOGGER.get(
            "FLIP_X", self.config.LOGGER.get("flip_x", False)
        )

        img_pred_complex_cpu = None
        coils_complex_cpu = None
        img_adj_rss_cpu = None

        try:
            # 1. Predict one volume in chunks, then move results off the GPU.
            with torch.no_grad():
                img_pred_raw, coils_pred_raw, _ = self.engine.reconstruct_volume(
                    t_val,
                    full_im_size,
                    out_channels=2,
                )

            img_pred_complex_cpu = torch.view_as_complex(
                img_pred_raw.contiguous()
            ).detach().cpu()

            if coils_pred_raw is not None:
                coils_complex_cpu = torch.view_as_complex(
                    coils_pred_raw.contiguous()
                ).permute(3, 0, 1, 2).detach().cpu()

            del img_pred_raw, coils_pred_raw
            gc.collect()
            torch.cuda.empty_cache()

            # 2. Build a smaller adjoint reference only for visualization.
            traj_f, kdata_f = self.dataModule.train_ds.get_frame_data(t_idx)

            configured_num_coils = int(
                self.config.MODEL.PARAMETERS.NUM_COILS
            )
            available_num_coils = int(kdata_f.shape[0])
            logging_max_coils = int(
                self.config.LOGGER.get("WANDB_ADJOINT_MAX_COILS", 4)
            )
            adjoint_num_coils = max(
                1,
                min(
                    configured_num_coils,
                    available_num_coils,
                    logging_max_coils,
                ),
            )

            if adjoint_num_coils < min(
                configured_num_coils, available_num_coils
            ):
                py_logger.info(
                    "Using %d coils for the W&B adjoint visualization "
                    "to reduce peak VRAM.",
                    adjoint_num_coils,
                )

            kdata_adj = kdata_f[:adjoint_num_coils]
            if isinstance(kdata_adj, torch.Tensor):
                kdata_adj = kdata_adj.to(self.device).contiguous()

            self.operator.setup(
                traj_f,
                im_size=full_im_size,
                n_coils=adjoint_num_coils,
            )

            with torch.no_grad():
                img_adj_multi = self.operator.adjoint_op(kdata_adj)

            if not isinstance(img_adj_multi, torch.Tensor):
                img_adj_multi = torch.from_numpy(img_adj_multi)

            if img_adj_multi.ndim == 5:
                img_adj_multi = img_adj_multi.squeeze(0)

            img_adj_rss_cpu = torch.sqrt(
                torch.sum(img_adj_multi.abs() ** 2, dim=0)
            ).detach().cpu()

            del img_adj_multi, kdata_adj
            gc.collect()
            torch.cuda.empty_cache()

            # 3. W&B image logging is now CPU-side.
            log_comparison_images(
                wandb_exp,
                img_pred_complex_cpu,
                img_adj_rss_cpu,
                z_idx=Z // 2,
                global_step=self.global_step,
                flip_y=flip_y,
                flip_x=flip_x,
            )

            if coils_complex_cpu is not None:
                log_coil_grid(
                    wandb_exp,
                    coils_complex_cpu,
                    z_idx=Z // 2,
                    global_step=self.global_step,
                    flip_y=flip_y,
                    flip_x=flip_x,
                )

            log_temporal_latents(
                wandb_exp,
                self.model_image,
                n_frames=self.dataModule.train_ds.n_frames,
                device=self.device,
                global_step=self.global_step,
            )

            # 4. Optional full temporal video remains explicitly opt-in.
            if bool(self.config.LOGGER.get("LOG_VIDEO", False)):
                z_indices = np.linspace(
                    Z // 4,
                    3 * Z // 4,
                    3,
                    endpoint=False,
                ).astype(int).tolist()

                num_vframes = int(self.dataModule.n_frames_vis)
                if num_vframes <= 1:
                    num_vframes = min(int(self.dataModule.n_frames), 20)

                t_centers = [
                    (i + 0.5) / num_vframes
                    for i in range(num_vframes)
                ]

                with torch.no_grad():
                    video_pred = self.engine.reconstruct_video(
                        z_indices,
                        full_im_size,
                        t_values=t_centers,
                    )
                video_pred_cpu = video_pred.detach().cpu()
                del video_pred
                torch.cuda.empty_cache()

                log_video_comparison(
                    wandb_exp,
                    video_pred_cpu,
                    global_step=self.global_step,
                    flip_y=flip_y,
                    flip_x=flip_x,
                )
                del video_pred_cpu
            else:
                py_logger.info(
                    "Skipping W&B reconstruction video because "
                    "LOGGER.LOG_VIDEO is false."
                )

        except torch.cuda.OutOfMemoryError as exc:
            py_logger.warning(
                "Skipping W&B epoch visualization after CUDA OOM: %s",
                exc,
            )
        finally:
            del img_pred_complex_cpu, coils_complex_cpu, img_adj_rss_cpu
            gc.collect()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # Optimiser
    # ------------------------------------------------------------------ #

    def configure_optimizers(self):
        """Adam with epoch-wise cosine annealing for Experiment C."""
        base_lr = float(self.config.OPTIMIZER.ADAM.LR)
        eta_min = float(
            self.config.LR_SCHEDULER.get("LR_MIN", 5.0e-6)
        )
        max_epochs = int(self.config.OPTIMIZER.MAX_EPOCHS)

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=base_lr,
            weight_decay=float(self.config.OPTIMIZER.ADAM.WD),
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=eta_min,
        )

        py_logger.info(
            "Using cosine LR decay for the entire run: "
            "base_lr=%.6g, eta_min=%.6g, T_max=%d epochs",
            base_lr,
            eta_min,
            max_epochs,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "name": "cosine_lr",
            },
        }


# ============================================================================
# Entry point
# ============================================================================

def main(config, datafile, device, train_flag, ckpt_file=None):
    out_subdir = build_save_dir(config)
    wandb_logdir = config.get("WANDB_LOGS", os.path.join(config.OUTPUT_DIR, "wandb_logs"))
    out_dir = os.path.join(config.OUTPUT_DIR, out_subdir)
    os.makedirs(wandb_logdir, exist_ok=True)
    wandb_project = config.get("WANDB_PROJECT", "dl-inr-mri")
    wandb_name = config.get("WANDB_NAME", out_subdir)
    wandb_logger = WandbLogger(project=wandb_project, name=wandb_name, save_dir=wandb_logdir)

    data = CFLConesModule(config, datafolder=datafile, save_dir=out_dir, acceleration=args.acceleration)
    model = MRReconINR(config, data, out_dir, device)

    torch.set_float32_matmul_precision("medium")

    checkpoint_cb = ModelCheckpoint(
        dirpath=out_dir,
        filename="model-{epoch:02d}",
        every_n_epochs=config.LOGGER.get("CHECKPOINT_EVERY_N_EPOCHS", 10),
        save_top_k=-1, verbose=True,
    )

    trainer = L.Trainer(
        accelerator="gpu", devices=device,
        logger=wandb_logger, callbacks=[checkpoint_cb],
        max_epochs=config.OPTIMIZER.MAX_EPOCHS,
        precision="16-mixed",
        log_every_n_steps=config.LOGGER.LOG_METRICS_EVERY_N_STEPS,
        accumulate_grad_batches=config.OPTIMIZER.GRAD_ACCUM_STEPS,
    )

    if train_flag == 0:
        trainer.fit(model, data, ckpt_path=ckpt_file)
    else:
        trainer.predict(model, data, ckpt_path=ckpt_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cones DCE INR training.")
    parser.add_argument("--config-file", type=str, required=True)
    parser.add_argument("--data-file", type=str, required=True)
    parser.add_argument("--acceleration", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ckpt", type=str)
    parser.add_argument("--devices", type=int, nargs="+")
    parser.add_argument("--train", nargs="?", type=int, default=0)
    args = parser.parse_args()

    config = load_cfg(args.config_file)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    main(config, args.data_file, args.devices, args.train,
         args.ckpt if args.resume else None)