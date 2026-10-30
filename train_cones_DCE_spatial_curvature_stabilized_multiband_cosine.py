"""
train_cones_DCE_spatial_curvature_stabilized_multiband_cosine.py — Cones DCE training with stabilized multi-band objectives and role-aware adaptive cuts.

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
from dl_inr.models.losses_stabilized_multiband import (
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
        """Return the current radial-curriculum weights based on epoch."""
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

    @staticmethod
    def _trajectory_radius(traj_f: torch.Tensor) -> torch.Tensor:
        """Return a flattened trajectory radius normalized to [0, 1]."""
        traj = torch.as_tensor(traj_f).detach().cpu().float()

        if traj.ndim != 2:
            raise ValueError(
                "Adaptive radial estimation expects a 2D trajectory. "
                f"Received shape {tuple(traj.shape)}."
            )

        if traj.shape[0] in (2, 3):
            radius = torch.linalg.vector_norm(traj, dim=0)
        elif traj.shape[-1] in (2, 3):
            radius = torch.linalg.vector_norm(traj, dim=-1)
        else:
            raise ValueError(
                "Cannot infer the k-space coordinate axis from trajectory "
                f"shape {tuple(traj.shape)}."
            )

        radius = radius.reshape(-1)
        if radius.numel() == 0:
            raise RuntimeError("The trajectory contains no samples.")

        max_radius = radius.max()
        if not torch.isfinite(max_radius) or max_radius <= 0:
            raise RuntimeError(
                "The trajectory radius is invalid or identically zero."
            )

        return (radius / max_radius).clamp(0.0, 1.0)

    @staticmethod
    def _fill_missing_1d_profile(
        profile: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Linearly interpolate missing bins in a one-dimensional profile."""
        profile = torch.as_tensor(profile).detach().cpu().double().reshape(-1)
        valid_mask = (
            torch.as_tensor(valid_mask).detach().cpu().bool().reshape(-1)
        )

        if profile.shape != valid_mask.shape:
            raise ValueError(
                "profile and valid_mask must have identical shapes."
            )

        valid_indices = torch.where(valid_mask & torch.isfinite(profile))[0]
        if valid_indices.numel() == 0:
            raise RuntimeError("The radial profile contains no valid bins.")

        if valid_indices.numel() == 1:
            return torch.full_like(profile, profile[valid_indices[0]])

        all_indices = np.arange(profile.numel(), dtype=np.float64)
        known_indices = valid_indices.numpy().astype(np.float64)
        known_values = profile[valid_indices].numpy()

        interpolated = np.interp(
            all_indices,
            known_indices,
            known_values,
        )
        return torch.from_numpy(interpolated).to(torch.float64)

    @staticmethod
    def _normalize_nonnegative_profile(
        profile: torch.Tensor,
        clip_quantile: float = 0.99,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        """Robustly normalize a nonnegative profile to unit mass."""
        profile = torch.as_tensor(profile).detach().cpu().double().reshape(-1)
        profile = torch.nan_to_num(
            profile,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)

        positive = profile[profile > 0]
        if positive.numel() == 0:
            raise RuntimeError("The profile contains no positive values.")

        clip_quantile = float(max(0.50, min(1.0, clip_quantile)))
        if clip_quantile < 1.0:
            upper = torch.quantile(positive, clip_quantile).clamp_min(eps)
            profile = profile.clamp(max=upper)

        return profile / profile.sum().clamp_min(eps)

    @staticmethod
    def _resize_1d_profile(
        profile: torch.Tensor,
        output_bins: int,
    ) -> torch.Tensor:
        """Linearly resize a one-dimensional profile."""
        profile = torch.as_tensor(profile).detach().cpu().float().reshape(1, 1, -1)
        if profile.shape[-1] == output_bins:
            return profile.reshape(-1).double()

        resized = F.interpolate(
            profile,
            size=int(output_bins),
            mode="linear",
            align_corners=True,
        )
        return resized.reshape(-1).double()

    @staticmethod
    def _dilate_binary_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
        mask = torch.as_tensor(mask).detach().cpu().bool()
        if mask.ndim != 3:
            raise ValueError(
                f"Expected a 3D mask, received shape {tuple(mask.shape)}."
            )
        radius = int(radius)
        if radius <= 0:
            return mask

        kernel_size = 2 * radius + 1
        pooled = F.max_pool3d(
            mask.float()[None, None],
            kernel_size=kernel_size,
            stride=1,
            padding=radius,
        )
        return pooled[0, 0] > 0.5

    @classmethod
    def _erode_binary_mask(cls, mask: torch.Tensor, radius: int) -> torch.Tensor:
        mask = torch.as_tensor(mask).detach().cpu().bool()
        return ~cls._dilate_binary_mask(~mask, radius)

    @staticmethod
    def _to_torch_array(value) -> torch.Tensor:
        """Convert torch, NumPy, or CuPy-like arrays to a torch tensor."""
        if isinstance(value, torch.Tensor):
            return value
        if hasattr(value, "get"):
            value = value.get()
        return torch.from_numpy(np.asarray(value))

    def _adaptive_profile_from_window(
        self,
        traj_f: torch.Tensor,
        target: torch.Tensor,
        adaptive_cfg,
    ):
        """Build a noise-corrected radial signal-energy histogram.

        The returned ``energy_sum`` is the sum of the configured compressed
        signal-energy statistic in each radial bin. ``sample_count`` records
        how many trajectory samples contributed to every bin. The scan-level
        estimator can therefore choose between the historical accumulated
        profile and the new density-normalized mean-per-sample profile.
        """
        num_bins = int(adaptive_cfg.get("NUM_BINS", 256))
        if num_bins < 8:
            raise ValueError("ADAPTIVE_BANDS.NUM_BINS must be at least 8.")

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

        radius = self._trajectory_radius(traj_f)
        target = torch.as_tensor(target).detach().cpu()

        measured_energy = torch.abs(target).float().square()
        if measured_energy.ndim > 1:
            measured_energy = measured_energy.reshape(
                measured_energy.shape[0],
                -1,
            )
        else:
            measured_energy = measured_energy.reshape(1, -1)

        n = min(radius.numel(), measured_energy.shape[-1])
        if n == 0:
            raise RuntimeError("The adaptive estimator received no samples.")
        radius = radius[:n]
        measured_energy = measured_energy[:, :n]

        raw_energy_total = measured_energy.double().sum()
        noise_floors = torch.zeros(
            measured_energy.shape[0],
            dtype=measured_energy.dtype,
        )

        if noise_correction:
            outer_mask = radius >= noise_radius_start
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

        # Average across coils only after per-coil noise subtraction so one
        # high-gain receive coil does not dominate boundary estimation.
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
        energy_sum.scatter_add_(0, bin_idx, profile_energy.double())
        sample_count.scatter_add_(
            0,
            bin_idx,
            torch.ones_like(profile_energy, dtype=torch.float64),
        )

        diagnostics = {
            "raw_energy_total": float(raw_energy_total.item()),
            "corrected_energy_total": float(corrected_energy_total.item()),
            "noise_floor_mean": float(noise_floors.double().mean().item()),
            "noise_floor_median": float(noise_floors.double().median().item()),
            "noise_radius_start": noise_radius_start,
            "num_coils": int(measured_energy.shape[0]),
            "num_samples": int(n),
        }
        return energy_sum, sample_count, diagnostics

    def _prepare_energy_profile(
        self,
        total_energy: torch.Tensor,
        total_count: torch.Tensor,
        adaptive_cfg,
    ):
        """Return the profile used by the cut estimator and its diagnostics."""
        total_energy = torch.as_tensor(total_energy).detach().cpu().double()
        total_count = torch.as_tensor(total_count).detach().cpu().double()

        if total_energy.shape != total_count.shape:
            raise ValueError("total_energy and total_count shapes do not match.")
        if total_count.sum() <= 0:
            raise RuntimeError("No k-space samples were accumulated.")

        density_normalize = bool(
            adaptive_cfg.get("DENSITY_NORMALIZE_PROFILE", False)
        )
        valid_bins = total_count > 0

        if density_normalize:
            profile = torch.zeros_like(total_energy)
            profile[valid_bins] = (
                total_energy[valid_bins] / total_count[valid_bins]
            )
            profile = self._fill_missing_1d_profile(profile, valid_bins)
            profile_mode = "mean_energy_per_sample"
        else:
            profile = total_energy.clone()
            profile_mode = "accumulated_energy"

        profile = torch.nan_to_num(
            profile,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)

        return profile, {
            "density_normalized": density_normalize,
            "profile_mode": profile_mode,
            "nonempty_bins": int(valid_bins.sum().item()),
            "empty_bins": int((~valid_bins).sum().item()),
        }

    @staticmethod
    def _apply_cut_safeguards(raw_cuts, adaptive_cfg):
        """Clamp cuts while preserving ordering and configured separation."""
        min_sep = float(adaptive_cfg.get("MIN_SEPARATION", 0.06))
        cut_mins = [
            float(x)
            for x in adaptive_cfg.get("CUT_MINS", [0.18, 0.38, 0.60])
        ]
        cut_maxs = [
            float(x)
            for x in adaptive_cfg.get("CUT_MAXS", [0.45, 0.70, 0.92])
        ]

        if len(raw_cuts) != 3 or len(cut_mins) != 3 or len(cut_maxs) != 3:
            raise ValueError("Exactly three cuts and three min/max bounds are required.")
        if min_sep <= 0:
            raise ValueError("ADAPTIVE_BANDS.MIN_SEPARATION must be positive.")

        c1_lower, c1_upper = cut_mins[0], cut_maxs[0]
        if c1_lower > c1_upper:
            raise ValueError("CUT_MINS[0] exceeds CUT_MAXS[0].")
        c1 = min(max(float(raw_cuts[0]), c1_lower), c1_upper)

        c2_lower = max(cut_mins[1], c1 + min_sep)
        c2_upper = cut_maxs[1]
        if c2_lower > c2_upper:
            raise ValueError(
                "Infeasible CUT2 bounds after applying MIN_SEPARATION."
            )
        c2 = min(max(float(raw_cuts[1]), c2_lower), c2_upper)

        c3_lower = max(cut_mins[2], c2 + min_sep)
        c3_upper = cut_maxs[2]
        if c3_lower > c3_upper:
            raise ValueError(
                "Infeasible CUT3 bounds after applying MIN_SEPARATION."
            )
        c3 = min(max(float(raw_cuts[2]), c3_lower), c3_upper)

        final_cuts = (float(c1), float(c2), float(c3))
        clamped = tuple(
            abs(float(raw_cuts[i]) - final_cuts[i]) > 1e-7
            for i in range(3)
        )
        return final_cuts, clamped

    @staticmethod
    def _band_fractions(profile: torch.Tensor, cuts):
        """Return a non-overlapping partition of profile mass by final cuts."""
        profile = torch.as_tensor(profile).detach().cpu().double().clamp_min(0.0)
        num_bins = profile.numel()
        total = profile.sum().clamp_min(1e-12)
        radius = torch.linspace(0.0, 1.0, num_bins, dtype=torch.float64)
        c1, c2, c3 = (float(c) for c in cuts)

        masks = (
            radius < c1,
            (radius >= c1) & (radius < c2),
            (radius >= c2) & (radius < c3),
            radius >= c3,
        )
        return tuple(
            float((profile[mask].sum() / total).item())
            for mask in masks
        )

    def _cuts_from_adaptive_profile(self, score_profile, adaptive_cfg):
        """Convert a nonnegative radial score profile into safeguarded cuts."""
        profile = torch.as_tensor(score_profile).detach().cpu().float().reshape(-1)
        num_bins = profile.numel()
        if num_bins < 8:
            raise ValueError("The adaptive score profile must contain at least 8 bins.")

        smooth_bins = int(adaptive_cfg.get("SMOOTH_BINS", 7))
        q_values = [
            float(q)
            for q in adaptive_cfg.get("CUM_IMPORTANCE_TARGETS", adaptive_cfg.get("CUM_ENERGY_CUTS", [0.70, 0.90, 0.98]))
        ]
        if len(q_values) != 3 or not (0 < q_values[0] < q_values[1] < q_values[2] < 1):
            raise ValueError(
                "CUM_IMPORTANCE_TARGETS must contain three increasing values in (0, 1)."
            )

        profile = torch.nan_to_num(
            profile,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)

        if smooth_bins > 1:
            if smooth_bins % 2 == 0:
                smooth_bins += 1
            smooth_bins = min(smooth_bins, num_bins if num_bins % 2 == 1 else num_bins - 1)
            kernel = torch.ones(1, 1, smooth_bins, dtype=profile.dtype) / float(smooth_bins)
            profile = F.conv1d(
                profile.view(1, 1, -1),
                kernel,
                padding=smooth_bins // 2,
            ).view(-1).clamp_min(0.0)

        cdf = torch.cumsum(profile, dim=0)
        if cdf[-1] <= 0:
            raise RuntimeError("The adaptive radial score contains no positive mass.")
        cdf = cdf / cdf[-1]

        q_tensor = torch.tensor(q_values, dtype=cdf.dtype)
        cut_indices = torch.searchsorted(cdf, q_tensor).clamp(0, num_bins - 1)
        raw_cuts = tuple(
            float(v)
            for v in (cut_indices.float() / float(num_bins - 1)).tolist()
        )
        final_cuts, clamped = self._apply_cut_safeguards(raw_cuts, adaptive_cfg)

        return final_cuts, {
            "profile": profile.detach().cpu().double(),
            "cdf": cdf.detach().cpu().double(),
            "raw_cuts": raw_cuts,
            "final_cuts": final_cuts,
            "clamped": clamped,
            "score_band_fractions": self._band_fractions(profile, final_cuts),
        }

    def _prepare_tissue_masks(self, dataset, utility_cfg, utility_im_size):
        """Create tissue, background, and internal-detail masks from the scout.

        The detail mask is derived from the gradient of the actual scout
        magnitude *inside an eroded tissue mask*. This deliberately avoids
        using the outer body/mask boundary as a surrogate for anatomical
        high-frequency detail.
        """
        if not hasattr(dataset, "scout_mask_cache"):
            raise RuntimeError(
                "CFLConesDataset does not expose scout_mask_cache. "
                "Keep DATASET.USE_MASK enabled."
            )

        base_mask = torch.as_tensor(dataset.scout_mask_cache).detach().cpu().bool().squeeze()
        if base_mask.ndim != 3:
            raise RuntimeError(
                f"Expected a 3D scout mask, received {tuple(base_mask.shape)}."
            )

        resized_mask = F.interpolate(
            base_mask.float()[None, None],
            size=tuple(int(v) for v in utility_im_size),
            mode="nearest",
        )[0, 0] > 0.5

        erosion = int(utility_cfg.get("TISSUE_EROSION_RADIUS", 1))
        dilation = int(utility_cfg.get("BACKGROUND_DILATION_RADIUS", 2))
        min_voxels = int(utility_cfg.get("MIN_MASK_VOXELS", 100))
        detail_q = float(utility_cfg.get("DETAIL_GRADIENT_QUANTILE", 0.70))
        detail_q = max(0.50, min(0.95, detail_q))

        tissue = self._erode_binary_mask(resized_mask, erosion)
        background = ~self._dilate_binary_mask(resized_mask, dilation)

        if int(tissue.sum()) < min_voxels:
            py_logger.warning(
                "Eroded tissue mask is too small (%d voxels); using the "
                "resized scout mask instead.", int(tissue.sum())
            )
            tissue = resized_mask
        if int(background.sum()) < min_voxels:
            py_logger.warning(
                "Dilated-background mask is too small (%d voxels); using "
                "the complement of the resized scout mask instead.",
                int(background.sum()),
            )
            background = ~resized_mask
        if int(tissue.sum()) < min_voxels or int(background.sum()) < min_voxels:
            raise RuntimeError("Unable to construct valid tissue/background masks.")

        if not hasattr(dataset, "scout_mag_cache"):
            raise RuntimeError(
                "scout_mag_cache is required for internal-detail estimation."
            )
        scout = torch.as_tensor(dataset.scout_mag_cache).detach().cpu().float().squeeze()
        if scout.ndim != 3:
            raise RuntimeError(
                f"Expected a 3D scout magnitude, received {tuple(scout.shape)}."
            )
        scout = F.interpolate(
            scout[None, None],
            size=tuple(int(v) for v in utility_im_size),
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        positive = scout[scout > 0]
        if positive.numel() > 0:
            scout = scout / torch.quantile(positive, 0.99).clamp_min(1e-8)
        scout = scout.clamp_min(0.0)

        gz, gy, gx = torch.gradient(scout, dim=(0, 1, 2))
        scout_grad = torch.sqrt(gz.square() + gy.square() + gx.square() + 1e-12)
        tissue_grad = scout_grad[tissue]
        if tissue_grad.numel() < min_voxels:
            raise RuntimeError("Not enough tissue voxels for detail-mask estimation.")
        threshold = torch.quantile(tissue_grad, detail_q)
        detail_mask = tissue & (scout_grad >= threshold)
        if int(detail_mask.sum()) < min_voxels:
            # Conservative fallback: top-half of tissue gradients.
            threshold = torch.quantile(tissue_grad, 0.50)
            detail_mask = tissue & (scout_grad >= threshold)
        if int(detail_mask.sum()) < min_voxels:
            raise RuntimeError("Unable to construct a valid internal-detail mask.")

        return tissue, background, detail_mask, scout_grad

    @staticmethod
    def _tissue_role_scores(
        rss_image: torch.Tensor,
        tissue_mask: torch.Tensor,
        background_mask: torch.Tensor,
        detail_mask: torch.Tensor,
        eps: float,
    ):
        """Measure broad-anatomy and refinement-detail utility of one band.

        Anatomy specificity uses band-limited image power in tissue vs
        background. Detail specificity uses *gradient power* in internal scout
        detail locations vs background gradient power, so a high-radius band
        is considered useful for refinement only when it actually carries
        anatomical edge/detail information rather than background noise.
        """
        rss = torch.as_tensor(rss_image).detach().cpu().float()
        tissue_mask = torch.as_tensor(tissue_mask).detach().cpu().bool()
        background_mask = torch.as_tensor(background_mask).detach().cpu().bool()
        detail_mask = torch.as_tensor(detail_mask).detach().cpu().bool()
        if not (rss.shape == tissue_mask.shape == background_mask.shape == detail_mask.shape):
            raise ValueError("RSS image and all role masks must have identical shapes.")

        power = rss.square()
        tissue_mean = power[tissue_mask].mean()
        background_mean = power[background_mask].mean()
        anatomy_specificity = torch.log1p(
            tissue_mean / (background_mean + eps)
        )
        tissue_fraction = power[tissue_mask].sum() / power.sum().clamp_min(eps)

        gz, gy, gx = torch.gradient(rss, dim=(0, 1, 2))
        grad_power = gz.square() + gy.square() + gx.square()
        detail_mean = grad_power[detail_mask].mean()
        background_grad_mean = grad_power[background_mask].mean()
        detail_specificity = torch.log1p(
            detail_mean / (background_grad_mean + eps)
        )
        detail_fraction = (
            grad_power[detail_mask].sum() / grad_power.sum().clamp_min(eps)
        )

        reliability = tissue_mean / (tissue_mean + background_mean + eps)
        return (
            float(anatomy_specificity.item()),
            float(detail_specificity.item()),
            float(tissue_fraction.item()),
            float(detail_fraction.item()),
            float(reliability.item()),
        )

    @staticmethod
    def _max_normalize_confidence(profile: torch.Tensor, eps: float = 1e-12):
        """Normalize a nonnegative role profile to [0, 1] for loss gating."""
        p = torch.as_tensor(profile).detach().cpu().double().reshape(-1)
        p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        return (p / p.max().clamp_min(eps)).clamp(0.0, 1.0)

    def _estimate_tissue_utility_profile(self, dataset, adaptive_cfg):
        """Estimate anatomy/detail utility from measured band-limited adjoints."""
        utility_cfg = adaptive_cfg.get("TISSUE_UTILITY", {})
        if not bool(utility_cfg.get("ENABLED", False)):
            raise RuntimeError("TISSUE_UTILITY is disabled.")

        num_utility_bins = int(utility_cfg.get("NUM_UTILITY_BINS", 16))
        num_windows = int(utility_cfg.get("NUM_TEMPORAL_WINDOWS", 4))
        max_coils = int(utility_cfg.get("MAX_COILS", 4))
        min_samples = int(utility_cfg.get("MIN_SAMPLES_PER_BIN", 32))
        image_downsample = int(utility_cfg.get("IMAGE_DOWNSAMPLE", 2))
        aggregation = str(utility_cfg.get("AGGREGATION", "median")).lower()
        eps = float(utility_cfg.get("EPS", 1e-8))
        coil_select_radius = float(utility_cfg.get("COIL_SELECTION_RADIUS", 0.20))

        if num_utility_bins < 4:
            raise ValueError("NUM_UTILITY_BINS must be at least 4.")
        if num_windows < 1 or max_coils < 1 or image_downsample < 1:
            raise ValueError(
                "NUM_TEMPORAL_WINDOWS, MAX_COILS, and IMAGE_DOWNSAMPLE must be positive."
            )

        full_im_size = tuple(int(v) for v in dataset.im_size)
        utility_im_size = tuple(max(16, int(np.ceil(v / image_downsample))) for v in full_im_size)
        tissue_mask, background_mask, detail_mask, scout_grad = self._prepare_tissue_masks(
            dataset, utility_cfg, utility_im_size
        )

        footprint = float(utility_cfg.get(
            "FOOTPRINT",
            adaptive_cfg.get("ESTIMATION_FOOTPRINT", self.config.DATASET.get("FOOTPRINT", 0.02)),
        ))
        backend = str(self.config.MODEL.PARAMETERS.get("NUFFT_BACKEND", "cufinufft"))

        anatomy_profiles, detail_profiles = [], []
        tissue_fraction_profiles, detail_fraction_profiles = [], []
        reliability_profiles = []
        selected_coils_per_window = []

        for window_idx in range(num_windows):
            t_center = (window_idx + 0.5) / float(num_windows)
            result = dataset.get_window(t_center, footprint)
            if getattr(dataset, "fat_water", False):
                coords, kspace = result[0][0], result[1][0]
            else:
                coords, kspace = result

            coords = torch.as_tensor(coords)
            kspace = torch.as_tensor(kspace)
            traj = coords[1:4]
            radius = self._trajectory_radius(traj)

            available_coils = int(kspace.shape[0])
            selected_count = min(max_coils, available_coils)
            central = radius <= coil_select_radius
            if int(central.sum()) < 32:
                central = radius <= max(0.30, coil_select_radius)
            if int(central.sum()) > 0 and selected_count < available_coils:
                coil_power = kspace[:, central].abs().float().square().mean(dim=1)
                coil_indices = torch.topk(coil_power, k=selected_count, largest=True).indices.sort().values
            else:
                coil_indices = torch.arange(selected_count, dtype=torch.long)
            selected_coils_per_window.append(coil_indices.tolist())

            kspace_device = kspace[coil_indices].to(self.device).contiguous()
            traj_cpu = traj.detach().cpu().contiguous()
            # Keep one full-trajectory operator per temporal window. Zeroing
            # out-of-band samples preserves identical NUFFT normalization for
            # all radial bands, making their utilities directly comparable.
            operator = MRIOperator(mode="nufft", backend=backend, wrt_data=False)
            operator.setup(
                traj_cpu, im_size=utility_im_size,
                n_coils=int(kspace_device.shape[0]), density=False,
            )

            anatomy = torch.full((num_utility_bins,), float("nan"), dtype=torch.float64)
            detail = torch.full_like(anatomy, float("nan"))
            tissue_fraction = torch.full_like(anatomy, float("nan"))
            detail_fraction = torch.full_like(anatomy, float("nan"))
            reliability = torch.full_like(anatomy, float("nan"))

            with torch.no_grad():
                for band_idx in range(num_utility_bins):
                    lo = band_idx / float(num_utility_bins)
                    hi = (band_idx + 1) / float(num_utility_bins)
                    band_mask = ((radius >= lo) & (radius <= hi)) if band_idx == num_utility_bins - 1 else ((radius >= lo) & (radius < hi))
                    if int(band_mask.sum()) < min_samples:
                        continue
                    band_mask_device = band_mask.to(
                        device=kspace_device.device, dtype=kspace_device.real.dtype
                    )
                    band_kspace = kspace_device * band_mask_device.unsqueeze(0)
                    img_multi = self._to_torch_array(operator.adjoint_op(band_kspace))
                    if img_multi.ndim == 5 and img_multi.shape[0] == 1:
                        img_multi = img_multi.squeeze(0)
                    if img_multi.ndim != 4:
                        raise RuntimeError(
                            "Band-limited adjoint returned unexpected shape "
                            f"{tuple(img_multi.shape)}; expected [C,Z,Y,X]."
                        )
                    rss = torch.sqrt(img_multi.abs().square().sum(dim=0) + eps).detach().cpu()
                    a, d, tf, df, rel = self._tissue_role_scores(
                        rss, tissue_mask, background_mask, detail_mask, eps
                    )
                    anatomy[band_idx] = a
                    detail[band_idx] = d
                    tissue_fraction[band_idx] = tf
                    detail_fraction[band_idx] = df
                    reliability[band_idx] = rel
                    del band_kspace, img_multi, rss

            del operator, kspace_device
            gc.collect()
            torch.cuda.empty_cache()

            for p in (anatomy, detail, tissue_fraction, detail_fraction, reliability):
                valid = torch.isfinite(p)
                p.copy_(self._fill_missing_1d_profile(p, valid))
            anatomy_profiles.append(anatomy)
            detail_profiles.append(detail)
            tissue_fraction_profiles.append(tissue_fraction)
            detail_fraction_profiles.append(detail_fraction)
            reliability_profiles.append(reliability)

        def aggregate(stack_list):
            stack = torch.stack(stack_list, dim=0)
            if aggregation == "median":
                return torch.median(stack, dim=0).values
            if aggregation == "mean":
                return stack.mean(dim=0)
            raise ValueError("TISSUE_UTILITY.AGGREGATION must be 'median' or 'mean'.")

        anatomy_coarse = aggregate(anatomy_profiles)
        detail_coarse = aggregate(detail_profiles)
        tissue_fraction_coarse = aggregate(tissue_fraction_profiles)
        detail_fraction_coarse = aggregate(detail_fraction_profiles)
        reliability_coarse = aggregate(reliability_profiles)

        output_bins = int(adaptive_cfg.get("NUM_BINS", 256))
        anatomy_resized = self._resize_1d_profile(anatomy_coarse, output_bins)
        detail_resized = self._resize_1d_profile(detail_coarse, output_bins)
        reliability_resized = self._resize_1d_profile(reliability_coarse, output_bins)

        return anatomy_resized, detail_resized, reliability_resized, {
            "anatomy_utility_coarse": anatomy_coarse,
            "detail_utility_coarse": detail_coarse,
            "tissue_fraction_coarse": tissue_fraction_coarse,
            "detail_fraction_coarse": detail_fraction_coarse,
            "reliability_coarse": reliability_coarse,
            "utility_im_size": utility_im_size,
            "selected_coils": selected_coils_per_window,
            "num_utility_windows": num_windows,
            "num_utility_bins": num_utility_bins,
            "tissue_voxels": int(tissue_mask.sum().item()),
            "detail_voxels": int(detail_mask.sum().item()),
            "background_voxels": int(background_mask.sum().item()),
            "scout_gradient_mean": float(scout_grad[tissue_mask].mean().item()),
        }

    def _combine_energy_and_tissue_profiles(
        self, energy_profile, anatomy_profile, detail_profile, reliability_profile, adaptive_cfg
    ):
        """Build cut score and four role-confidence profiles.

        Cut score separates three concepts rather than collapsing all tissue
        information into one scalar: measured spectral energy, broad anatomy,
        and internal refinement detail.
        """
        utility_cfg = adaptive_cfg.get("TISSUE_UTILITY", {})
        energy_w = float(utility_cfg.get("CUT_ENERGY_WEIGHT", 0.50))
        anatomy_w = float(utility_cfg.get("CUT_ANATOMY_WEIGHT", 0.30))
        detail_w = float(utility_cfg.get("CUT_DETAIL_WEIGHT", 0.20))
        weights = torch.tensor([energy_w, anatomy_w, detail_w], dtype=torch.float64).clamp_min(0.0)
        if weights.sum() <= 0:
            raise ValueError("At least one CUT_*_WEIGHT must be positive.")
        weights = weights / weights.sum()

        energy_norm = self._normalize_nonnegative_profile(
            energy_profile, clip_quantile=float(utility_cfg.get("ENERGY_CLIP_QUANTILE", 1.0))
        )
        anatomy_norm = self._normalize_nonnegative_profile(
            anatomy_profile, clip_quantile=float(utility_cfg.get("ANATOMY_CLIP_QUANTILE", 0.99))
        )
        detail_norm = self._normalize_nonnegative_profile(
            detail_profile, clip_quantile=float(utility_cfg.get("DETAIL_CLIP_QUANTILE", 0.99))
        )
        combined = weights[0] * energy_norm + weights[1] * anatomy_norm + weights[2] * detail_norm
        combined = combined / combined.sum().clamp_min(1e-12)

        anatomy_conf = self._max_normalize_confidence(anatomy_profile)
        detail_conf = self._max_normalize_confidence(detail_profile)
        reliability_conf = self._max_normalize_confidence(reliability_profile)
        low_role = anatomy_conf
        mid_low_role = (0.70 * anatomy_conf + 0.30 * detail_conf).clamp(0.0, 1.0)
        mid_high_role = (0.30 * anatomy_conf + 0.70 * detail_conf).clamp(0.0, 1.0)
        # High refinement requires both demonstrated internal detail and a
        # tissue-dominant (not background-dominant) band response.
        high_role = (detail_conf * reliability_conf).clamp(0.0, 1.0)

        return combined, {
            "energy_profile_normalized": energy_norm,
            "anatomy_profile_normalized": anatomy_norm,
            "detail_profile_normalized": detail_norm,
            "combined_profile_unsmoothed": combined,
            "cut_energy_weight": float(weights[0]),
            "cut_anatomy_weight": float(weights[1]),
            "cut_detail_weight": float(weights[2]),
            "role_profiles": {
                "low": low_role,
                "mid_low": mid_low_role,
                "mid_high": mid_high_role,
                "high": high_role,
            },
        }

    def _save_adaptive_profile_plot(self, profile_data):
        if not bool(
            self.config.LOGGER.get("LOG_ADAPTIVE_PROFILE_PLOT", True)
        ):
            return None

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            os.makedirs(self.outdir, exist_ok=True)
            plot_path = os.path.join(
                self.outdir,
                "adaptive_hybrid_profile_diagnostics.png",
            )

            final_profile = torch.as_tensor(
                profile_data["profile"]
            ).detach().cpu().numpy()
            x = np.linspace(0.0, 1.0, final_profile.size)

            fig, ax = plt.subplots(figsize=(10, 5.5))
            energy_norm = profile_data.get("energy_profile_normalized")
            tissue_norm = profile_data.get("anatomy_profile_normalized")
            detail_norm = profile_data.get("detail_profile_normalized")
            if energy_norm is not None:
                ax.plot(
                    x,
                    torch.as_tensor(energy_norm).cpu().numpy(),
                    label="density-normalized energy",
                    linewidth=1.8,
                )
            if tissue_norm is not None:
                ax.plot(
                    x,
                    torch.as_tensor(tissue_norm).cpu().numpy(),
                    label="anatomy utility",
                    linewidth=1.8,
                )
            if detail_norm is not None:
                ax.plot(
                    x,
                    torch.as_tensor(detail_norm).cpu().numpy(),
                    label="internal-detail utility",
                    linewidth=1.8,
                )
            ax.plot(
                x,
                final_profile,
                label="final cut score",
                linewidth=2.2,
            )

            for idx, cut in enumerate(profile_data["final_cuts"], start=1):
                ax.axvline(cut, linestyle="--", linewidth=1.2, label=f"cut{idx}={cut:.3f}")

            ax.set_xlabel("Normalized k-space radius")
            ax.set_ylabel("Normalized profile mass")
            ax.set_title(
                "Adaptive radial boundary diagnostics\n"
                f"method={profile_data.get('method_used', 'unknown')}"
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, ncol=2)
            fig.tight_layout()
            fig.savefig(plot_path, dpi=180)
            plt.close(fig)
            return plot_path
        except Exception as exc:
            py_logger.warning("Could not save adaptive profile plot: %s", exc)
            return None

    def _log_adaptive_cuts(
        self,
        cuts,
        source: str,
        diagnostics=None,
        profile_data=None,
    ):
        """Log and save scan-level adaptive-boundary diagnostics."""
        method_used = (
            profile_data.get("method_used", "unknown")
            if profile_data
            else "unknown"
        )
        py_logger.info(
            "Adaptive radial cuts frozen from %s using %s: "
            "CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
            source,
            method_used,
            cuts[0],
            cuts[1],
            cuts[2],
        )

        log_values = {
            "rcl/band_mode": method_used,
            "rcl/cut1": cuts[0],
            "rcl/cut2": cuts[1],
            "rcl/cut3": cuts[2],
        }

        if diagnostics:
            raw_total = float(diagnostics.get("raw_energy_total", 0.0))
            corrected_total = float(diagnostics.get("corrected_energy_total", 0.0))
            retained = corrected_total / max(raw_total, 1e-12)
            py_logger.info(
                "Adaptive diagnostics: noise_floor_mean=%.6e, "
                "noise_floor_median=%.6e, corrected/raw energy=%.4f, "
                "profile_mode=%s, empty_bins=%d",
                float(diagnostics.get("noise_floor_mean", 0.0)),
                float(diagnostics.get("noise_floor_median", 0.0)),
                retained,
                diagnostics.get("profile_mode", "unknown"),
                int(diagnostics.get("empty_bins", 0)),
            )
            log_values.update(
                {
                    "rcl/noise_floor_mean": float(diagnostics.get("noise_floor_mean", 0.0)),
                    "rcl/noise_floor_median": float(diagnostics.get("noise_floor_median", 0.0)),
                    "rcl/corrected_energy_fraction": retained,
                    "rcl/density_normalized": int(bool(diagnostics.get("density_normalized", False))),
                    "rcl/empty_radial_bins": int(diagnostics.get("empty_bins", 0)),
                }
            )

        if profile_data:
            raw_cuts = profile_data.get("raw_cuts", cuts)
            energy_raw_cuts = profile_data.get("energy_raw_cuts", raw_cuts)
            clamped = profile_data.get("clamped", (False, False, False))
            energy_fracs = profile_data.get(
                "band_energy_fractions",
                (0.0, 0.0, 0.0, 0.0),
            )
            score_fracs = profile_data.get(
                "score_band_fractions",
                (0.0, 0.0, 0.0, 0.0),
            )

            py_logger.info(
                "Energy-only raw cuts: CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
                *energy_raw_cuts,
            )
            py_logger.info(
                "Final-score raw cuts before safeguards: "
                "CUT1=%.4f, CUT2=%.4f, CUT3=%.4f",
                *raw_cuts,
            )
            py_logger.info(
                "Final-cut signal-energy fractions: low=%.4f, "
                "mid_low=%.4f, mid_high=%.4f, high=%.4f",
                *energy_fracs,
            )
            py_logger.info(
                "Cut safeguards activated: CUT1=%s, CUT2=%s, CUT3=%s",
                *clamped,
            )

            log_values.update(
                {
                    "rcl/energy_raw_cut1": energy_raw_cuts[0],
                    "rcl/energy_raw_cut2": energy_raw_cuts[1],
                    "rcl/energy_raw_cut3": energy_raw_cuts[2],
                    "rcl/raw_cut1": raw_cuts[0],
                    "rcl/raw_cut2": raw_cuts[1],
                    "rcl/raw_cut3": raw_cuts[2],
                    "rcl/cut1_clamped": int(bool(clamped[0])),
                    "rcl/cut2_clamped": int(bool(clamped[1])),
                    "rcl/cut3_clamped": int(bool(clamped[2])),
                    "rcl/energy_fraction_low": energy_fracs[0],
                    "rcl/energy_fraction_mid_low": energy_fracs[1],
                    "rcl/energy_fraction_mid_high": energy_fracs[2],
                    "rcl/energy_fraction_high": energy_fracs[3],
                    "rcl/score_fraction_low": score_fracs[0],
                    "rcl/score_fraction_mid_low": score_fracs[1],
                    "rcl/score_fraction_mid_high": score_fracs[2],
                    "rcl/score_fraction_high": score_fracs[3],
                    "rcl/band_width_low": cuts[0],
                    "rcl/band_width_mid_low": cuts[1] - cuts[0],
                    "rcl/band_width_mid_high": cuts[2] - cuts[1],
                    "rcl/band_width_high": 1.0 - cuts[2],
                }
            )

            if profile_data.get("cut_energy_weight") is not None:
                log_values["rcl/cut_energy_weight"] = float(profile_data["cut_energy_weight"])
            if profile_data.get("cut_anatomy_weight") is not None:
                log_values["rcl/cut_anatomy_weight"] = float(profile_data["cut_anatomy_weight"])
            if profile_data.get("cut_detail_weight") is not None:
                log_values["rcl/cut_detail_weight"] = float(profile_data["cut_detail_weight"])

            try:
                os.makedirs(self.outdir, exist_ok=True)

                def _numpy_or_empty(value):
                    if value is None:
                        return np.empty((0,), dtype=np.float32)
                    return torch.as_tensor(value).detach().cpu().numpy()

                save_values = {
                    "radial_sample_count": _numpy_or_empty(
                        profile_data.get("sample_count")
                    ),
                    "energy_sum_profile": _numpy_or_empty(
                        profile_data.get("energy_sum_profile")
                    ),
                    "energy_profile_for_cuts": _numpy_or_empty(
                        profile_data.get("energy_profile_for_cuts")
                    ),
                    "energy_profile_normalized": _numpy_or_empty(
                        profile_data.get("energy_profile_normalized")
                    ),
                    "tissue_utility_coarse": _numpy_or_empty(
                        profile_data.get("tissue_utility_coarse")
                    ),
                    "tissue_utility_interpolated": _numpy_or_empty(
                        profile_data.get("tissue_utility_interpolated")
                    ),
                    "anatomy_profile_normalized": _numpy_or_empty(
                        profile_data.get("anatomy_profile_normalized")
                    ),
                    "detail_profile_normalized": _numpy_or_empty(
                        profile_data.get("detail_profile_normalized")
                    ),
                    "anatomy_utility_interpolated": _numpy_or_empty(
                        profile_data.get("anatomy_utility_interpolated")
                    ),
                    "detail_utility_interpolated": _numpy_or_empty(
                        profile_data.get("detail_utility_interpolated")
                    ),
                    "reliability_interpolated": _numpy_or_empty(
                        profile_data.get("reliability_interpolated")
                    ),
                    "combined_profile_unsmoothed": _numpy_or_empty(
                        profile_data.get("combined_profile_unsmoothed")
                    ),
                    "combined_profile_smoothed": torch.as_tensor(
                        profile_data["profile"]
                    ).cpu().numpy(),
                    "combined_cdf": torch.as_tensor(profile_data["cdf"]).cpu().numpy(),
                    "tissue_fraction_coarse": _numpy_or_empty(
                        profile_data.get("tissue_fraction_coarse")
                    ),
                    "energy_raw_cuts": np.asarray(energy_raw_cuts, dtype=np.float32),
                    "final_score_raw_cuts": np.asarray(raw_cuts, dtype=np.float32),
                    "final_cuts": np.asarray(cuts, dtype=np.float32),
                    "cut_clamped": np.asarray(clamped, dtype=np.bool_),
                    "band_energy_fractions": np.asarray(energy_fracs, dtype=np.float32),
                    "band_score_fractions": np.asarray(score_fracs, dtype=np.float32),
                    "noise_floor_mean": np.float32(
                        diagnostics.get("noise_floor_mean", 0.0) if diagnostics else 0.0
                    ),
                    "noise_floor_median": np.float32(
                        diagnostics.get("noise_floor_median", 0.0) if diagnostics else 0.0
                    ),
                    "method_used": np.asarray(method_used),
                    "cut_energy_weight": np.float32(profile_data.get("cut_energy_weight", 1.0)),
                    "cut_anatomy_weight": np.float32(profile_data.get("cut_anatomy_weight", 0.0)),
                    "cut_detail_weight": np.float32(profile_data.get("cut_detail_weight", 0.0)),
                }
                diagnostics_path = os.path.join(
                    self.outdir,
                    "adaptive_hybrid_profile_diagnostics.npz",
                )
                np.savez(diagnostics_path, **save_values)
                py_logger.info(
                    "Saved adaptive boundary diagnostics to %s",
                    diagnostics_path,
                )
            except Exception as exc:
                py_logger.warning("Could not save adaptive diagnostics: %s", exc)

            plot_path = self._save_adaptive_profile_plot(profile_data)
            if plot_path is not None:
                profile_data["plot_path"] = plot_path

        wandb_exp = self._wandb_experiment
        if wandb_exp is not None:
            wandb_exp.log(log_values, step=self.global_step)
            plot_path = profile_data.get("plot_path") if profile_data else None
            if plot_path:
                try:
                    import wandb
                    wandb_exp.log(
                        {"rcl/adaptive_profile_plot": wandb.Image(plot_path)},
                        step=self.global_step,
                    )
                except Exception as exc:
                    py_logger.warning("Could not log adaptive plot to W&B: %s", exc)

    def _estimate_adaptive_radial_cuts_from_dataset(self, curriculum_cfg):
        """Estimate deterministic scan-level role-aware adaptive cuts."""
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})
        if hasattr(self, "_adaptive_radial_cuts"):
            return self._adaptive_radial_cuts

        dataset = self.dataModule.train_ds
        num_windows = max(1, int(adaptive_cfg.get("ESTIMATION_NUM_WINDOWS", 8)))
        max_coils = max(1, int(adaptive_cfg.get(
            "ESTIMATION_MAX_COILS", self.config.MODEL.PARAMETERS.NUM_COILS
        )))
        footprint = float(adaptive_cfg.get(
            "ESTIMATION_FOOTPRINT", self.config.DATASET.get("FOOTPRINT", 0.02)
        ))
        num_bins = int(adaptive_cfg.get("NUM_BINS", 256))

        total_energy = torch.zeros(num_bins, dtype=torch.float64)
        total_count = torch.zeros(num_bins, dtype=torch.float64)
        aggregate = {
            "raw_energy_total": 0.0, "corrected_energy_total": 0.0,
            "noise_floor_mean_sum": 0.0, "noise_floor_median_sum": 0.0,
            "windows": 0,
        }
        for window_idx in range(num_windows):
            t_center = (window_idx + 0.5) / float(num_windows)
            result = dataset.get_window(t_center, footprint)
            if getattr(dataset, "fat_water", False):
                coords, kspace = result[0][0], result[1][0]
            else:
                coords, kspace = result
            coords, kspace = torch.as_tensor(coords), torch.as_tensor(kspace)
            traj = coords[1:4]
            kspace = kspace[:min(max_coils, int(kspace.shape[0]))]
            window_energy, window_count, window_diag = self._adaptive_profile_from_window(
                traj, kspace, adaptive_cfg
            )
            total_energy += window_energy
            total_count += window_count
            aggregate["raw_energy_total"] += window_diag["raw_energy_total"]
            aggregate["corrected_energy_total"] += window_diag["corrected_energy_total"]
            aggregate["noise_floor_mean_sum"] += window_diag["noise_floor_mean"]
            aggregate["noise_floor_median_sum"] += window_diag["noise_floor_median"]
            aggregate["windows"] += 1

        energy_profile, profile_diagnostics = self._prepare_energy_profile(
            total_energy, total_count, adaptive_cfg
        )
        energy_cuts, energy_cut_data = self._cuts_from_adaptive_profile(
            energy_profile, adaptive_cfg
        )

        requested_method = str(adaptive_cfg.get("METHOD", "density_normalized_energy")).lower()
        tissue_cfg = adaptive_cfg.get("TISSUE_UTILITY", {})
        tissue_requested = bool(tissue_cfg.get("ENABLED", False)) and requested_method in {
            "hybrid_energy_tissue_utility", "hybrid_tissue_energy",
            "tissue_aware", "tissue_role_aware",
        }

        final_cuts, final_cut_data = energy_cuts, energy_cut_data
        method_used = "density_normalized_energy" if profile_diagnostics["density_normalized"] else "adaptive_energy_noise_corrected"
        anatomy_profile = detail_profile = reliability_profile = None
        tissue_details = {}
        energy_norm = self._normalize_nonnegative_profile(energy_profile, clip_quantile=1.0)
        combination_details = {
            "energy_profile_normalized": energy_norm,
            "anatomy_profile_normalized": None,
            "detail_profile_normalized": None,
            "combined_profile_unsmoothed": energy_norm,
            "cut_energy_weight": 1.0,
            "cut_anatomy_weight": 0.0,
            "cut_detail_weight": 0.0,
            "role_profiles": None,
        }

        if tissue_requested:
            try:
                anatomy_profile, detail_profile, reliability_profile, tissue_details = self._estimate_tissue_utility_profile(
                    dataset, adaptive_cfg
                )
                combined_profile, combination_details = self._combine_energy_and_tissue_profiles(
                    energy_profile, anatomy_profile, detail_profile,
                    reliability_profile, adaptive_cfg
                )
                final_cuts, final_cut_data = self._cuts_from_adaptive_profile(
                    combined_profile, adaptive_cfg
                )

                # High-frequency refinement must not begin before the scan
                # demonstrates actual internal-detail utility. This is a
                # conservative lower bound on CUT3, not a replacement for the
                # combined-score CDF.
                role_cfg = tissue_cfg.get("ROLE_AWARE_LOSS", {})
                onset_threshold = float(role_cfg.get("HIGH_DETAIL_ONSET_THRESHOLD", 0.45))
                high_role = combination_details["role_profiles"]["high"]
                radius_grid = torch.linspace(0.0, 1.0, high_role.numel(), dtype=torch.float64)
                eligible = (high_role >= onset_threshold) & (radius_grid >= final_cuts[1] + float(adaptive_cfg.get("MIN_SEPARATION", 0.06)))
                if bool(eligible.any()):
                    detail_onset = float(radius_grid[torch.where(eligible)[0][0]].item())
                    adjusted_raw = (
                        final_cut_data["raw_cuts"][0],
                        final_cut_data["raw_cuts"][1],
                        max(final_cut_data["raw_cuts"][2], detail_onset),
                    )
                    final_cuts, clamped = self._apply_cut_safeguards(adjusted_raw, adaptive_cfg)
                    final_cut_data["raw_cuts"] = adjusted_raw
                    final_cut_data["final_cuts"] = final_cuts
                    final_cut_data["clamped"] = clamped
                    final_cut_data["score_band_fractions"] = self._band_fractions(
                        final_cut_data["profile"], final_cuts
                    )
                    final_cut_data["high_detail_onset"] = detail_onset
                method_used = "tissue_role_aware"
                self._adaptive_role_profiles = combination_details["role_profiles"]
            except Exception as exc:
                py_logger.warning(
                    "Tissue-role estimation failed; falling back to prepared energy profile: %s", exc
                )
                method_used = "density_normalized_energy_fallback" if profile_diagnostics["density_normalized"] else "energy_fallback"
                self._adaptive_role_profiles = None

        n_windows = max(1, int(aggregate["windows"]))
        diagnostics = {
            "raw_energy_total": aggregate["raw_energy_total"],
            "corrected_energy_total": aggregate["corrected_energy_total"],
            "noise_floor_mean": aggregate["noise_floor_mean_sum"] / n_windows,
            "noise_floor_median": aggregate["noise_floor_median_sum"] / n_windows,
            **profile_diagnostics,
        }
        final_cut_data.update({
            "method_used": method_used,
            "sample_count": total_count,
            "energy_sum_profile": total_energy,
            "energy_profile_for_cuts": energy_profile,
            "energy_profile_normalized": combination_details["energy_profile_normalized"],
            "anatomy_utility_interpolated": anatomy_profile,
            "detail_utility_interpolated": detail_profile,
            "reliability_interpolated": reliability_profile,
            "anatomy_profile_normalized": combination_details.get("anatomy_profile_normalized"),
            "detail_profile_normalized": combination_details.get("detail_profile_normalized"),
            "combined_profile_unsmoothed": combination_details["combined_profile_unsmoothed"],
            "cut_energy_weight": combination_details["cut_energy_weight"],
            "cut_anatomy_weight": combination_details["cut_anatomy_weight"],
            "cut_detail_weight": combination_details["cut_detail_weight"],
            "energy_raw_cuts": energy_cut_data["raw_cuts"],
            "energy_final_cuts": energy_cuts,
            "band_energy_fractions": self._band_fractions(energy_cut_data["profile"], final_cuts),
            "anatomy_utility_coarse": tissue_details.get("anatomy_utility_coarse"),
            "detail_utility_coarse": tissue_details.get("detail_utility_coarse"),
            "tissue_fraction_coarse": tissue_details.get("tissue_fraction_coarse"),
            "detail_fraction_coarse": tissue_details.get("detail_fraction_coarse"),
            "reliability_coarse": tissue_details.get("reliability_coarse"),
            "utility_im_size": tissue_details.get("utility_im_size"),
        })

        self._adaptive_radial_cuts = final_cuts
        self._adaptive_profile_data = final_cut_data
        self._log_adaptive_cuts(
            final_cuts,
            source=f"{num_windows} deterministic temporal windows, up to {max_coils} coils",
            diagnostics=diagnostics,
            profile_data=final_cut_data,
        )
        return final_cuts

    def _estimate_adaptive_radial_cuts(
        self,
        traj_f: torch.Tensor,
        target: torch.Tensor,
        curriculum_cfg,
    ):
        """Energy-only fallback used if scan-level initialization failed."""
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})
        if hasattr(self, "_adaptive_radial_cuts"):
            return self._adaptive_radial_cuts

        energy_sum, sample_count, diagnostics = self._adaptive_profile_from_window(
            traj_f,
            target,
            adaptive_cfg,
        )
        energy_profile, profile_diagnostics = self._prepare_energy_profile(
            energy_sum,
            sample_count,
            adaptive_cfg,
        )
        cuts, profile_data = self._cuts_from_adaptive_profile(
            energy_profile,
            adaptive_cfg,
        )

        method_used = (
            "density_normalized_energy_first_window_fallback"
            if profile_diagnostics["density_normalized"]
            else "energy_first_window_fallback"
        )
        profile_data.update(
            {
                "method_used": method_used,
                "sample_count": sample_count,
                "energy_sum_profile": energy_sum,
                "energy_profile_for_cuts": energy_profile,
                "energy_profile_normalized": self._normalize_nonnegative_profile(
                    energy_profile
                ),
                "tissue_utility_interpolated": None,
                "tissue_profile_normalized": None,
                "energy_weight": 1.0,
                "tissue_weight": 0.0,
                "energy_raw_cuts": profile_data["raw_cuts"],
                "band_energy_fractions": self._band_fractions(
                    profile_data["profile"],
                    cuts,
                ),
            }
        )
        diagnostics.update(profile_diagnostics)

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
                cut1 = curriculum_cfg.get("CUT1", 0.30)
                cut2 = curriculum_cfg.get("CUT2", 0.52)
                cut3 = curriculum_cfg.get("CUT3", 0.75)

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
                    role_profiles=getattr(self, "_adaptive_role_profiles", None),
                    role_floors={
                        "low": float(adaptive_cfg.get("TISSUE_UTILITY", {}).get("ROLE_AWARE_LOSS", {}).get("LOW_FLOOR", 0.80)),
                        "mid_low": float(adaptive_cfg.get("TISSUE_UTILITY", {}).get("ROLE_AWARE_LOSS", {}).get("MID_LOW_FLOOR", 0.55)),
                        "mid_high": float(adaptive_cfg.get("TISSUE_UTILITY", {}).get("ROLE_AWARE_LOSS", {}).get("MID_HIGH_FLOOR", 0.25)),
                        "high": float(adaptive_cfg.get("TISSUE_UTILITY", {}).get("ROLE_AWARE_LOSS", {}).get("HIGH_FLOOR", 0.03)),
                    },
                    band_objectives=curriculum_cfg.get("BAND_OBJECTIVES", {}),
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
            # The cosine scheduler is epoch-based. In manual optimization it
            # is stepped once in on_train_epoch_end, not once per batch.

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
            batch_size=1,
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
        # The epoch-based scheduler is stepped in on_train_epoch_end.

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
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=1,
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

        # Estimate mathematical energy boundaries before the first optimizer
        # step. The estimate is deterministic and frozen for the run.
        curriculum_cfg = self.config.MODEL.get(
            "RADIAL_CURRICULUM",
            {},
        )
        adaptive_cfg = curriculum_cfg.get("ADAPTIVE_BANDS", {})
        if bool(adaptive_cfg.get("ENABLED", False)):
            try:
                self._estimate_adaptive_radial_cuts_from_dataset(
                    curriculum_cfg
                )
            except Exception as exc:
                py_logger.warning(
                    "Scan-level adaptive cut estimation failed; "
                    "the first training window will be used as fallback: %s",
                    exc,
                )

        wandb_exp = self._wandb_experiment
        if wandb_exp is None:
            return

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
        """Step manual schedulers and log requested W&B visualizations."""
        if not self.automatic_optimization:
            scheduler = self.lr_schedulers()
            if scheduler is not None:
                scheduler.step()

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
        """Adam with epoch-wise cosine annealing for Experiment A."""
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