#!/usr/bin/env python3
"""
run_pipeline_RLC_stabilized_multiband_tissue_role_aware_wb.py — Research-informed multi-band tissue-role-aware adaptive-cut pipeline.

Single entry point to run a full 4D MRI reconstruction
from a raw .cfl scan file.

Example Usage:
    CUDA_VISIBLE_DEVICES=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH=/mnt/dense2/ctang/forEfe/mri-inr-production:$PYTHONPATH \
    TMPDIR=/mnt/dense2/ctang/forEfe/tmp \
    TMP=/mnt/dense2/ctang/forEfe/tmp \
    TEMP=/mnt/dense2/ctang/forEfe/tmp \
    MPLCONFIGDIR=/mnt/dense2/ctang/forEfe/mri-inr-production/outputs/cache/matplotlib \
    TORCH_HOME=/mnt/dense2/ctang/forEfe/mri-inr-production/outputs/cache/torch \
    XDG_CACHE_HOME=/mnt/dense2/ctang/forEfe/mri-inr-production/outputs/cache \
    python3 deploy/run_pipeline_RLC_stabilized_multiband_tissue_role_aware_wb.py \
    --input /mnt/dense/tjao/data/22Jun26_Ex49043_Ser9 \
    --config /mnt/dense2/ctang/forEfe/mri-inr-production/dl_inr/config/config_RCL_stabilizedMultiBand_tissueRoleAware_cosineLR.yaml \
    --epochs 25 \
    --output_dir /mnt/dense2/ctang/forEfe/mri-inr-production/outputs/072026_1213_hilodecay_curllate_samplingfactortransititon_25epochs_22Jun26_Ex49043_Ser9 \
    --device 0 \
    --coils_per_step 8 \
    --sampling_factor 2 \
    --sampling_switch_epoch 25 \
    --wandb \
    --wandb_entity esakarya \
    --wandb_project INR_MRI \
    --wandb_name RCL_example_run

Change the ouput and input direction and also the GPU intented to use to run the code
can be chnaged by the user and run directly via the terminal. 

    # With W&B visualisation:
    python deploy/run_pipeline.py --input /path/to/scan --wandb

Flow:
    1. Load & Setup  — Parse .cfl data, load YAML config, apply CLI overrides.
    2. Training      — Run MRReconINR from the hybrid tissue-aware trainer via Lightning Trainer.
    3. Final Render  — Use InferenceEngine with torch.no_grad() + .eval().
    4. Output        — Save volumes as .npy and .cfl.

dl_inr v0.1.0 — Production Pipeline
"""

import os
import sys
import time
import logging
import argparse
import random
import contextlib

import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig, ListConfig
from omegaconf.base import ContainerMetadata
"""
I changed the omegaconf imports to help with my 
checkpoint saves and the below imports as well 
for the same reason
"""
import torch.serialization
torch.serialization.add_safe_globals([DictConfig, ListConfig]) 


import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

# ---------------------------------------------------------------------------
# dl_inr imports (v0.1 canonical paths)
# ---------------------------------------------------------------------------
from dl_inr.config.config import load_cfg
from dl_inr.utils.generation import InferenceEngine
from dl_inr.data.INRDataModule import CFLConesModule
from dl_inr.fileio.folder_param import build_save_dir

# Import the known-working Lightning module from train_cones_DCE
from dl_inr.train.train_cones_DCE_spatial_curvature_stabilized_multiband_cosine import MRReconINR


DEFAULT_CONFIG = "dl_inr/config/config_RCL_stabilizedMultiBand_tissueRoleAware_cosineLR.yaml"


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_pipeline")


# ---------------------------------------------------------------------------
# CFL writer (self-contained, no BART dependency)
# ---------------------------------------------------------------------------

def write_cfl(filename: str, data: np.ndarray) -> None:
    """Write a complex numpy array in CFL format (BART-compatible).

    Creates ``filename.cfl`` (binary) and ``filename.hdr`` (dimensions).

    Args:
        filename: Output path without extension.
        data: Complex numpy array of any shape.
    """
    with open(filename + ".hdr", "w") as hdr:
        hdr.write("# Dimensions\n")
        hdr.write(" ".join(str(d) for d in data.shape) + "\n")
    data.astype(np.complex64).tofile(filename + ".cfl")
    logger.info(f"CFL written: {filename}.cfl  shape={data.shape}")

def export_all_frame_pngs(
    volume_4d: np.ndarray,
    output_dir: str,
    z_idx: int | None = None,
    percentile: float = 99.9,
) -> None:
    """Export all temporal frames from a 4D reconstruction as PNGs.

    Args:
        volume_4d: Complex or magnitude array with shape [T, Z, Y, X].
        output_dir: Directory where PNGs will be saved.
        z_idx: Z-slice index to export. If None, uses middle slice.
        percentile: Intensity percentile used for display windowing.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mag = np.abs(volume_4d)

    if mag.ndim != 4:
        raise ValueError(f"Expected volume_4d shape [T, Z, Y, X], got {mag.shape}")

    T, Z, Y, X = mag.shape

    # Middle axial slice. For Z=136, this gives z_idx=68.
    if z_idx is None:
        z_idx = Z // 2

    png_dir = os.path.join(output_dir, "png_frames")
    os.makedirs(png_dir, exist_ok=True)

    # Common display window across all frames at this slice.
    vmin = 0.0
    vmax = np.percentile(mag[:, z_idx, :, :], percentile)

    if vmax <= vmin:
        vmax = float(mag[:, z_idx, :, :].max()) + 1e-8

    logger.info(
        f"  → Exporting {T} PNG frames at z={z_idx} to {png_dir}"
    )
    logger.info(
        f"  → PNG display window: vmin={vmin:.4e}, vmax={vmax:.4e}"
    )

    for t in range(T):
        img = mag[t, z_idx]
        save_path = os.path.join(png_dir, f"frame_{t:02d}_z{z_idx}.png")

        plt.figure(figsize=(8, 7))
        im = plt.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        plt.colorbar(im)
        plt.title(f"Frame {t} - Slice Number {z_idx} out of {Z}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

    logger.info(f"  ✓ PNG frames saved: {png_dir}")
# ---------------------------------------------------------------------------
# OOM-safe rendering
# ---------------------------------------------------------------------------

def safe_reconstruct_volume(
    engine: InferenceEngine,
    t_val: float,
    im_size,
    out_channels: int = 2,
    initial_chunk_size: int = 2**17,
    min_chunk_size: int = 2**12,
):
    """Reconstruct a volume with automatic OOM fallback.

    Halves chunk_size on CUDA OOM and retries until chunk_size < min_chunk_size.

    Args:
        engine: Configured InferenceEngine.
        t_val: Normalised time [0, 1].
        im_size: (Z, Y, X) volume dimensions.
        out_channels: INR output channels.
        initial_chunk_size: Starting chunk size.
        min_chunk_size: Minimum chunk size before aborting.

    Returns:
        Tuple of (img_pred, coil_pred, b0_pred) — all on CPU.
    """
    chunk = initial_chunk_size
    while chunk >= min_chunk_size:
        try:
            engine.chunk_size = chunk
            return engine.reconstruct_volume(t_val, im_size, out_channels=out_channels)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            chunk //= 2
            logger.warning(f"GPU OOM during render — halving chunk_size to {chunk}")
    raise RuntimeError(
        f"GPU OOM: could not render even with chunk_size={min_chunk_size}. "
        "Try a GPU with more VRAM or reduce im_size."
    )


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage_setup(args):
    """Stage 1: Load config, apply overrides, prepare data module."""
    logger.info("=" * 60)
    logger.info("STAGE 1: Load & Setup")
    logger.info("=" * 60)

    config = load_cfg(args.config)
    logger.info(f"Config loaded from: {args.config}")

    loss_mode = config.MODEL.get("LOSS_MODE", None)
    logger.info(f"  → LOSS_MODE: {loss_mode}")

    if str(loss_mode).lower() != "radial_curriculum":
        raise ValueError(
            f"This pipeline expects MODEL.LOSS_MODE='radial_curriculum', "
            f"but got {loss_mode!r}. Check that you are using the correct config."
        )

    if "RADIAL_CURRICULUM" not in config.MODEL:
        raise ValueError(
            "MODEL.RADIAL_CURRICULUM block is missing from the config."
        )

    logger.info("  ✓ Radial curriculum config detected.")

    adaptive_cfg = config.MODEL.RADIAL_CURRICULUM.get(
        "ADAPTIVE_BANDS", {}
    )
    if not bool(adaptive_cfg.get("ENABLED", False)):
        raise ValueError(
            "This pipeline requires "
            "MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.ENABLED=true."
        )

    adaptive_method = str(
        adaptive_cfg.get("METHOD", "")
    ).lower()
    supported_methods = {
        "density_normalized_energy",
        "hybrid_energy_tissue_utility",
        "hybrid_tissue_energy",
        "tissue_aware",
        "tissue_role_aware",
    }
    if adaptive_method not in supported_methods:
        raise ValueError(
            "Unsupported adaptive boundary method for this pipeline: "
            f"{adaptive_method!r}. Expected one of {sorted(supported_methods)}."
        )

    if not bool(adaptive_cfg.get("DENSITY_NORMALIZE_PROFILE", False)):
        raise ValueError(
            "The updated estimator requires "
            "ADAPTIVE_BANDS.DENSITY_NORMALIZE_PROFILE=true."
        )

    scheduler_name = str(
        config.LR_SCHEDULER.get("NAME", "")
    ).lower()
    if scheduler_name not in {
        "cosineannealinglr",
        "cosine",
        "cosine_annealing",
    }:
        raise ValueError(
            "Experiment A requires LR_SCHEDULER.NAME=CosineAnnealingLR."
        )


    curriculum_cfg = config.MODEL.RADIAL_CURRICULUM
    band_normalization = str(
        curriculum_cfg.get("BAND_NORMALIZATION", "")
    ).lower()

    if band_normalization != "global_weighted":
        raise ValueError(
            "Stabilized MultiBand V2 requires "
            "MODEL.RADIAL_CURRICULUM.BAND_NORMALIZATION=global_weighted. "
            f"Received {band_normalization!r}."
        )

    if not bool(
        adaptive_cfg.get("NOISE_FLOOR_CORRECTION", False)
    ):
        raise ValueError(
            "Corrected Experiment A requires adaptive "
            "NOISE_FLOOR_CORRECTION=true."
        )

    compression = str(
        adaptive_cfg.get("ENERGY_COMPRESSION", "unset")
    ).lower()
    if compression not in {"sqrt", "square_root"}:
        raise ValueError(
            "Corrected Experiment A requires "
            "ADAPTIVE_BANDS.ENERGY_COMPRESSION=sqrt."
        )

    logger.info(
        "  ✓ Updated adaptive estimator: method=%s, "
        "density-normalized profile + cosine LR.",
        adaptive_method,
    )


    # CLI overrides
    if args.epochs is not None:
        config.OPTIMIZER.MAX_EPOCHS = args.epochs
        logger.info(f"  → epochs overridden to {args.epochs}")

    if args.num_frames is not None:
        config.DATASET.N_FRAMES = args.num_frames
        logger.info(f"  → num_frames overridden to {args.num_frames}")

    if args.footprint is not None:
        config.DATASET.FOOTPRINT = args.footprint
        logger.info(f"  → footprint overridden to {args.footprint}")

    if args.sampling_factor is not None:
        if args.sampling_factor < 1:
            raise ValueError("--sampling_factor must be at least 1.")

        sampling_start = int(args.sampling_factor)

        # Keep the sampling factor constant unless a distinct final factor is
        # explicitly supplied. This prevents --sampling_factor 2 from silently
        # becoming a 2 -> 1 schedule.
        if args.sampling_factor_final is None:
            sampling_final = sampling_start
        else:
            if args.sampling_factor_final < 1:
                raise ValueError("--sampling_factor_final must be at least 1.")
            sampling_final = int(args.sampling_factor_final)

        config.MODEL.PARAMETERS.sampling_factor = sampling_start
        config.MODEL.PARAMETERS.SAMPLING_FACTOR_START = sampling_start
        config.MODEL.PARAMETERS.SAMPLING_FACTOR_FINAL = sampling_final

        logger.info(
            "  → sampling factors overridden: "
            f"start={sampling_start}, final={sampling_final}"
        )

    if args.sampling_switch_epoch is not None:
        if args.sampling_switch_epoch < 0:
            raise ValueError("--sampling_switch_epoch must be nonnegative.")

        config.MODEL.PARAMETERS.SAMPLING_FACTOR_SWITCH_EPOCH = int(
            args.sampling_switch_epoch
        )
        logger.info(
            "  → sampling switch epoch overridden to "
            f"{args.sampling_switch_epoch}"
        )

    if args.coils_per_step is not None:
        config.MODEL.PARAMETERS.coils_per_step = args.coils_per_step
        logger.info(f"  → coils_per_step overridden to {args.coils_per_step}")

    if args.lr is not None:
        config.OPTIMIZER.ADAM.LR = args.lr
        logger.info(f"  → learning rate overridden to {args.lr}")

    if args.loss_type is not None:
        config.MODEL.LOSS_TYPE = args.loss_type
        logger.info(f"  → loss_type overridden to {args.loss_type}")

    if args.adaptive_method is not None:
        config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.METHOD = args.adaptive_method
        tissue_cfg = config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get(
            "TISSUE_UTILITY", {}
        )
        tissue_cfg.ENABLED = args.adaptive_method in {
            "hybrid_energy_tissue_utility",
            "tissue_role_aware",
        }
        logger.info("  → adaptive method overridden to %s", args.adaptive_method)

    tissue_cfg = config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get(
        "TISSUE_UTILITY", {}
    )
    for cli_name, cfg_name in (
        ("cut_energy_weight", "CUT_ENERGY_WEIGHT"),
        ("cut_anatomy_weight", "CUT_ANATOMY_WEIGHT"),
        ("cut_detail_weight", "CUT_DETAIL_WEIGHT"),
    ):
        value = getattr(args, cli_name)
        if value is not None:
            if value < 0:
                raise ValueError(f"--{cli_name} must be nonnegative.")
            tissue_cfg[cfg_name] = float(value)
            logger.info("  → %s overridden to %.4f", cfg_name, value)

    logger.info(
        "  → Sampling curriculum: "
        f"{config.MODEL.PARAMETERS.get('SAMPLING_FACTOR_START', 'unset')} "
        "→ "
        f"{config.MODEL.PARAMETERS.get('SAMPLING_FACTOR_FINAL', 'unset')} "
        "at epoch "
        f"{config.MODEL.PARAMETERS.get('SAMPLING_FACTOR_SWITCH_EPOCH', 'unset')}"
    )
    logger.info(
        "  → Spatial curvature: "
        f"weight={config.MODEL.PARAMETERS.get('SPATIAL_CURV_WEIGHT', 0.0)}, "
        f"start_epoch="
        f"{config.MODEL.PARAMETERS.get('SPATIAL_CURV_START_EPOCH', 0)}"
    )

    # Device
    device_idx = args.device
    if not torch.cuda.is_available():
        logger.error("CUDA is not available. This pipeline requires a GPU.")
        sys.exit(1)
    logger.info(f"  → Device:  cuda:{device_idx}")
    logger.info(f"  → GPU:     {torch.cuda.get_device_name(device_idx)}")
    logger.info(
        f"  → VRAM:    "
        f"{torch.cuda.get_device_properties(device_idx).total_memory / 1e9:.1f} GB"
    )

    # Output dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"  → Output:  {output_dir}")

    # Seed
    seed = config.get("SEED", 914)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    logger.info(f"  → Seed:    {seed}")

    # Data module
    logger.info(f"  → CFL input: {args.input}")
    data_module = CFLConesModule(
        config,
        datafolder=args.input,
        save_dir=output_dir,
        acceleration=args.acceleration,
    )
    data_module.setup()
    logger.info(
        f"  → im_size={data_module.train_ds.im_size}, "
        f"n_frames={data_module.n_frames}"
    )

    resolved_config_path = os.path.join(output_dir, "resolved_config.yaml")
    OmegaConf.save(config, resolved_config_path, resolve=True)
    logger.info(f"  → Resolved config saved: {resolved_config_path}")

    return config, data_module, device_idx, output_dir


def stage_train(config, data_module, device_idx, output_dir, args):
    """Stage 2: Train MRReconINR via the known-working Lightning Trainer.

    Uses the research-informed multi-band tissue-role-aware Lightning module with optional
    W&B logging (default: CSVLogger only).
    """
    logger.info("=" * 60)
    logger.info("STAGE 2: Training")
    logger.info("=" * 60)

    torch.set_float32_matmul_precision("high") # i changed it medium -> high

    # --- Logger ---
    if args.wandb:
        wandb_logdir = config.get(
            "WANDB_LOGS", os.path.join(output_dir, "wandb_logs")
        )
        os.makedirs(wandb_logdir, exist_ok=True)
        wandb_entity = (
            args.wandb_entity
            or config.get("WANDB_ENTITY", "esakarya")
            or os.environ.get("WANDB_ENTITY")
        )
        wandb_project = (
            args.wandb_project
            or config.get("WANDB_PROJECT", "INR_MRI")
            or os.environ.get("WANDB_PROJECT")
        )
        wandb_name = (
            args.wandb_name
            or config.get("WANDB_NAME", os.path.basename(output_dir))
            or os.environ.get("WANDB_NAME")
        )

        if args.wandb_mode is not None:
            os.environ["WANDB_MODE"] = args.wandb_mode

        pl_logger = WandbLogger(
            entity=wandb_entity,
            project=wandb_project,
            name=wandb_name,
            save_dir=wandb_logdir,
            log_model=config.get("WANDB_LOG_MODEL", False),
            save_code=True,
        )

        pl_logger.log_hyperparams(
            OmegaConf.to_container(config, resolve=True)
        )

        logger.info(
            "  → W&B logger: "
            f"entity={wandb_entity}, "
            f"project={wandb_project}, "
            f"run={wandb_name}, "
            f"mode={os.environ.get('WANDB_MODE', 'online')}"
        )
    else:
        pl_logger = CSVLogger(save_dir=output_dir, name="metrics")
        logger.info(f"  → CSV logger (pass --wandb to enable W&B)")

    # --- Checkpoint callback ---
    ckpt_every = config.LOGGER.get("CHECKPOINT_EVERY_N_EPOCHS", 10)
    checkpoint_cb = ModelCheckpoint(
        dirpath=output_dir,
        filename="model-{epoch:02d}",
        every_n_epochs=ckpt_every,
        save_top_k=-1,
        verbose=True,
    )

    # --- Research-informed multi-band tissue-role-aware Lightning model ---
    device_str = f"cuda:{device_idx}"
    model = MRReconINR(config, data_module, output_dir, device_str)

    param_count_img = sum(p.numel() for p in model.model_image.parameters())
    param_count_coil = (
        sum(p.numel() for p in model.model_coil.parameters())
        if model.model_coil is not None else 0
    )
    logger.info(f"  → AnatomicINR params: {param_count_img:,}")
    logger.info(f"  → CoilINR params:     {param_count_coil:,}")
    logger.info(f"  → Max epochs:         {config.OPTIMIZER.MAX_EPOCHS}")
    logger.info(f"  → LR:                 {config.OPTIMIZER.ADAM.LR}")
    logger.info(f"  → Gradient caching:   {config.MODEL.PARAMETERS.get('GRADIENT_CACHING', False)}")
    logger.info(
        "  → Adaptive cuts enabled: "
        f"{config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get('ENABLED', False)}"
    )
    logger.info(
        "  → Adaptive method:       "
        f"{config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get('METHOD', 'unset')}"
    )
    logger.info(
        "  → Density normalization: "
        f"{config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get('DENSITY_NORMALIZE_PROFILE', False)}"
    )
    tissue_cfg = config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get(
        "TISSUE_UTILITY", {}
    )
    logger.info(
        "  → Tissue-role utility:   enabled=%s, cut_energy=%s, "
        "cut_anatomy=%s, cut_detail=%s, bins=%s, windows=%s, max_coils=%s",
        tissue_cfg.get("ENABLED", False),
        tissue_cfg.get("CUT_ENERGY_WEIGHT", "unset"),
        tissue_cfg.get("CUT_ANATOMY_WEIGHT", "unset"),
        tissue_cfg.get("CUT_DETAIL_WEIGHT", "unset"),
        tissue_cfg.get("NUM_UTILITY_BINS", "unset"),
        tissue_cfg.get("NUM_TEMPORAL_WINDOWS", "unset"),
        tissue_cfg.get("MAX_COILS", "unset"),
    )
    band_obj = config.MODEL.RADIAL_CURRICULUM.get("BAND_OBJECTIVES", {})
    logger.info(
        "  → Band objective:        %s (%s)",
        band_obj.get("VERSION", "unset"),
        "enabled" if band_obj.get("ENABLED", False) else "disabled",
    )
    logger.info(
        "  → Noise correction:     "
        f"{config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get('NOISE_FLOOR_CORRECTION', False)}"
    )
    logger.info(
        "  → Energy compression:   "
        f"{config.MODEL.RADIAL_CURRICULUM.ADAPTIVE_BANDS.get('ENERGY_COMPRESSION', 'unset')}"
    )
    logger.info(
        "  → Band normalization:   "
        f"{config.MODEL.RADIAL_CURRICULUM.get('BAND_NORMALIZATION', 'unset')}"
    )
    logger.info(
        "  → LR scheduler:        "
        f"{config.LR_SCHEDULER.get('NAME', 'unset')} "
        f"(eta_min={config.LR_SCHEDULER.get('LR_MIN', 'unset')})"
    )
    logger.info(
        "  → Initial NUFFT videos: "
        f"{config.LOGGER.get('LOG_INITIAL_NUFFT_VIDEOS', False)}"
    )

    # --- Trainer (mirrors train_cones_DCE exactly) ---
    trainer = L.Trainer(
        accelerator="gpu",
        devices=[device_idx],
        logger=pl_logger,
        callbacks=[checkpoint_cb],
        max_epochs=config.OPTIMIZER.MAX_EPOCHS,
        precision="16-mixed",
        log_every_n_steps=config.LOGGER.LOG_METRICS_EVERY_N_STEPS,
        accumulate_grad_batches=config.OPTIMIZER.GRAD_ACCUM_STEPS,
        limit_val_batches=0,
    )

    # --- Resume from checkpoint if requested ---
    ckpt_path = args.resume_ckpt if args.resume_ckpt else None
    if ckpt_path:
        logger.info(f"  → Resuming from: {ckpt_path}")

    logger.info("  → Starting trainer.fit() ...")
    trainer.fit(model, data_module, ckpt_path=ckpt_path)

    logger.info("  Training complete.")
    return model, pl_logger


def stage_render(
    model,
    data_module,
    config,
    device_idx,
    output_dir,
    experiment_logger=None,
):
    """Stage 3: Final high-resolution 4D reconstruction + save."""
    logger.info("=" * 60)
    logger.info("STAGE 3: Final Render")
    logger.info("=" * 60)

    device_str = f"cuda:{device_idx}"
    train_ds = data_module.train_ds
    im_size = train_ds.im_size
    n_frames = data_module.n_frames
    Z, Y, X = im_size

    # Lightning leaves models on CPU after trainer.fit() — move back to GPU
    model.model_image.to(device_str).eval()
    if model.model_coil is not None:
        model.model_coil.to(device_str).eval()

    engine = InferenceEngine(
        anatomic_model=model.model_image,
        coil_model=model.model_coil,
        chunk_size=2**14,
        device=device_str,
    )

    logger.info(f"  → Volume: {im_size}   Frames: {n_frames}")
    logger.info("  → Rendering with torch.no_grad() + .eval()")

    t_values = [t / max(n_frames - 1, 1) for t in range(n_frames)]
    volume_4d = np.zeros((n_frames, Z, Y, X), dtype=np.complex64)

    # Use EMA parameters if model has them
    ema_ctx = (
        model.ema.average_parameters()
        if model.ema is not None
        else contextlib.nullcontext()
    )

    t_start = time.time()
    with ema_ctx:
        for t_idx, t_val in enumerate(t_values):
            img_pred, _, _ = safe_reconstruct_volume(
                engine, t_val, im_size, out_channels=2,
            )
            # img_pred: [Z, Y, X, 2] float32 CPU tensor
            img_complex = torch.view_as_complex(img_pred.contiguous())
            volume_4d[t_idx] = img_complex.numpy()

            if (t_idx + 1) % max(1, n_frames // 5) == 0:
                logger.info(
                    f"    Frame {t_idx + 1:3d}/{n_frames} | "
                    f"peak mag = {np.abs(volume_4d[t_idx]).max():.4f}"
                )

    elapsed = time.time() - t_start
    logger.info(f"  Render complete in {elapsed:.1f}s")

    # -------------------------------------------------------------------------
    # STAGE 4: Save outputs
    # -------------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STAGE 4: Save Outputs")
    logger.info("=" * 60)

    # Complex volume — .npy
    npy_path = os.path.join(output_dir, "reconstruction_4d.npy")
    np.save(npy_path, volume_4d)
    logger.info(f"  ✓ NPY (complex):   {npy_path}  {volume_4d.shape}")

    # Magnitude — .npy (convenient for quick viewing)
    mag_path = os.path.join(output_dir, "reconstruction_4d_magnitude.npy")
    np.save(mag_path, np.abs(volume_4d).astype(np.float32))
    logger.info(f"  ✓ NPY (magnitude): {mag_path}")
    # Export lightweight PNG previews for every temporal frame.
    # This avoids opening the huge .npy file just to inspect frames.
    export_all_frame_pngs(
        volume_4d=volume_4d,
        output_dir=output_dir,
        z_idx=None,          # None = middle z-slice
        percentile=99.5,
    )

    if isinstance(experiment_logger, WandbLogger):
        png_dir = os.path.join(output_dir, "png_frames")
        frame_paths = sorted(
            os.path.join(png_dir, filename)
            for filename in os.listdir(png_dir)
            if filename.lower().endswith(".png")
        )

        if frame_paths:
            experiment_logger.log_image(
                key="final_reconstruction_frames",
                images=frame_paths,
                caption=[
                    f"Final reconstruction frame {idx}"
                    for idx in range(len(frame_paths))
                ],
            )
            logger.info(
                f"  ✓ Uploaded {len(frame_paths)} final frames to W&B"
            )
    # BART-compatible CFL
    cfl_path = os.path.join(output_dir, "reconstruction_4d")
    write_cfl(cfl_path, volume_4d)

    # Final model weights
    final_ckpt = os.path.join(output_dir, "model_final.pt")
    torch.save(
        {
            "model_image_state_dict": model.model_image.state_dict(),
            "model_coil_state_dict": (
                model.model_coil.state_dict() if model.model_coil is not None else None
            ),
            "ema_state_dict": model.ema.state_dict() if model.ema is not None else None,
            "config": OmegaConf.to_container(config, resolve=True),
            "im_size": im_size,
            "n_frames": n_frames,
        },
        final_ckpt,
    )
    logger.info(f"  ✓ Final weights:   {final_ckpt}")

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Output dir:   {output_dir}")
    logger.info(f"  Volume shape: {volume_4d.shape}")
    logger.info(f"  Peak mag:     {np.abs(volume_4d).max():.6f}")
    logger.info("=" * 60)

    return volume_4d


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "dl_inr v0.1 — Cones DCE INR Reconstruction Pipeline.\n"
            "Runs training + high-resolution 4D render from a .cfl scan."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to the raw .cfl scan (without extension).",
    )
    parser.add_argument(
        "--config", type=str, default=DEFAULT_CONFIG,
        help=f"Path to YAML config. Default: {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override max training epochs (default: from config).",
    )
    parser.add_argument(
        "--num_frames", type=int, default=None,
        help="Override number of temporal frames (DATASET.N_FRAMES).",
    )
    parser.add_argument(
        "--footprint", type=float, default=None,
        help="Override k-space temporal footprint per frame (DATASET.FOOTPRINT).",
    )
    parser.add_argument(
        "--sampling_factor", type=int, default=None,
        help=(
            "Set the starting stochastic image-domain sampling factor. "
            "It remains constant unless --sampling_factor_final is supplied."
        ),
    )
    parser.add_argument(
        "--sampling_factor_final",
        type=int,
        default=None,
        help="Optional final sampling factor. Omit for a constant factor.",
    )
    parser.add_argument(
        "--sampling_switch_epoch",
        type=int,
        default=None,
        help=(
            "Epoch when the sampling curriculum switches from "
            "SAMPLING_FACTOR_START to SAMPLING_FACTOR_FINAL."
        ),
    )
    parser.add_argument(
        "--coils_per_step", type=int, default=None,
        help="Override number of coils used per training step (MODEL.PARAMETERS.coils_per_step).",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override Adam learning rate (OPTIMIZER.ADAM.LR).",
    )
    parser.add_argument(
        "--loss_type", type=str, default=None, choices=["l1", "l2", "HDR"],
        help="Override k-space loss type (MODEL.LOSS_TYPE). Choices: l1, l2, HDR.",
    )
    parser.add_argument(
        "--adaptive_method",
        type=str,
        choices=[
            "density_normalized_energy",
            "hybrid_energy_tissue_utility",
            "tissue_role_aware",
        ],
        default=None,
        help=(
            "Override the adaptive cut estimator. tissue_role_aware uses "
            "density-normalized energy, anatomy utility, and detail utility."
        ),
    )
    parser.add_argument(
        "--cut_energy_weight",
        type=float,
        default=None,
        help="Override CUT_ENERGY_WEIGHT for adaptive boundary estimation.",
    )
    parser.add_argument(
        "--cut_anatomy_weight",
        type=float,
        default=None,
        help="Override CUT_ANATOMY_WEIGHT for adaptive boundary estimation.",
    )
    parser.add_argument(
        "--cut_detail_weight",
        type=float,
        default=None,
        help="Override CUT_DETAIL_WEIGHT for adaptive boundary estimation.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/",
        help="Output directory (default: ./outputs/).",
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="CUDA device index (default: 0).",
    )
    parser.add_argument(
        "--acceleration", type=int, default=1,
        help="Acceleration factor for data loading (default: 1).",
    )
    parser.add_argument(
        "--wandb", action="store_true", default=False,
        help="Enable W&B logging for training visualisation (default: off).",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help=(
            "W&B entity. Defaults to config WANDB_ENTITY, then 'esakarya'."
        ),
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project name. Defaults to config WANDB_PROJECT or INR_MRI.",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="W&B run name. Defaults to config WANDB_NAME.",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        choices=["online", "offline", "disabled"],
        default=None,
        help="W&B mode. Use online for normal syncing.",
    )
    parser.add_argument(
        "--resume_ckpt", type=str, default=None,
        help="Path to a Lightning .ckpt file to resume training from.",
    )

    args = parser.parse_args()

    # Run pipeline
    config, data_module, device_idx, output_dir = stage_setup(args)
    model, experiment_logger = stage_train(
        config,
        data_module,
        device_idx,
        output_dir,
        args,
    )
    stage_render(
        model,
        data_module,
        config,
        device_idx,
        output_dir,
        experiment_logger=experiment_logger,
    )

    if isinstance(experiment_logger, WandbLogger):
        experiment_logger.experiment.finish()


if __name__ == "__main__":
    main()