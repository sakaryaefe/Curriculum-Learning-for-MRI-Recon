"""
losses.py — Data fidelity and regularisation losses for MRI INR training.

Consolidates loss functions from ``utils/metrics.py`` and the VICReg
temporal regulariser from ``train_INR_cones_im.py``.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn as nn


# ---------------------------------------------------------------------------
# Data fidelity losses
# ---------------------------------------------------------------------------

def kspace_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "l1",
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Original k-space data fidelity loss.

    Args:
        pred: Predicted k-space, complex or real.
        target: Reference/measured k-space, complex or real.
        loss_type: "l1", "l2", or "hdr".
        weight: Optional per-sample weight.

    Returns:
        Scalar loss.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have same shape. "
            f"Got pred={pred.shape}, target={target.shape}"
        )

    if pred.is_complex():
        diff = torch.view_as_real(pred - target)
    else:
        diff = pred - target

    if weight is not None:
        diff = diff * weight

    loss_type = loss_type.lower()

    if loss_type == "l1":
        return torch.mean(torch.abs(diff))
    elif loss_type == "l2":
        return torch.sqrt(torch.mean(diff**2))
    elif loss_type == "hdr":
        return torch.mean(torch.log1p(torch.abs(diff)))
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


def _kspace_error_and_radius(
    pred: torch.Tensor,
    target: torch.Tensor,
    ktraj: torch.Tensor,
    complex_last_dim: bool = False,
):
    """Helper for trajectory-aware k-space losses.

    Args:
        pred: Predicted k-space.
        target: Measured/reference k-space.
        ktraj: K-space trajectory with shape [N, 2] or [N, 3].
        complex_last_dim: True if complex values are stored as [..., 2].

    Returns:
        error: |pred - target|, usually shape [C, N] or [B, C, N].
        radius: normalized k-space radius, shape [N].
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have same shape. "
            f"Got pred={pred.shape}, target={target.shape}"
        )

    residual = pred - target

    if complex_last_dim:
        if residual.shape[-1] != 2:
            raise ValueError(
                "complex_last_dim=True requires last dimension to be 2."
            )
        error = torch.linalg.vector_norm(residual, dim=-1)
    else:
        error = torch.abs(residual)

    ktraj = ktraj.to(device=error.device, dtype=error.dtype)

    if ktraj.ndim != 2:
        raise ValueError(
            f"Expected ktraj shape [N, 2] or [N, 3]. Got {ktraj.shape}."
        )

    # Allow [3, N] or [2, N].
    if ktraj.shape[0] in (2, 3) and ktraj.shape[1] not in (2, 3):
        ktraj = ktraj.T

    if ktraj.shape[-1] not in (2, 3):
        raise ValueError(
            f"ktraj should have last dimension 2 or 3. Got {ktraj.shape}."
        )

    radius = torch.linalg.vector_norm(ktraj, dim=-1)
    radius = radius / (torch.max(radius) + 1e-12)

    if error.shape[-1] != radius.shape[0]:
        raise ValueError(
            f"Last dimension of error must match k-space samples. "
            f"error shape={error.shape}, radius shape={radius.shape}. "
            f"This probably means your k-space sample dimension is not last."
        )

    return error, radius


def freq_balanced_kspace_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ktraj: torch.Tensor,
    gamma: float = 0.25,
    floor: float = 0.4,
    eps: float = 1e-3,
    base: str = "charbonnier",
    complex_last_dim: bool = False,
) -> torch.Tensor:
    """Frequency-balanced k-space loss.

    Gives higher relative weight to outer k-space samples.
    This can improve sharpness, but may also amplify high-frequency noise.
    """
    if not hasattr(freq_balanced_kspace_loss, "_printed"):
        print("[DEBUG] Using freq_balanced_kspace_loss")
        print("[DEBUG] pred:", pred.shape, pred.dtype)
        print("[DEBUG] target:", target.shape, target.dtype)
        print("[DEBUG] ktraj:", ktraj.shape, ktraj.dtype)
        print("[DEBUG] gamma:", gamma, "floor:", floor)
        freq_balanced_kspace_loss._printed = True

    error, radius = _kspace_error_and_radius(
        pred=pred,
        target=target,
        ktraj=ktraj,
        complex_last_dim=complex_last_dim,
    )

    weights = floor + (1.0 - floor) * radius.pow(gamma)

    while weights.ndim < error.ndim:
        weights = weights.unsqueeze(0)

    weighted_error = error * weights

    base = base.lower()

    if base == "charbonnier":
        return torch.mean(torch.sqrt(weighted_error.pow(2) + eps**2))
    elif base == "l1":
        return torch.mean(weighted_error)
    elif base == "l2":
        return torch.sqrt(torch.mean(weighted_error.pow(2)) + eps**2)
    else:
        raise ValueError(f"Unknown base loss: {base}")


def hilo_kspace_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ktraj: torch.Tensor,
    loss_type: str = "l1",
    low_cut: float = 0.35,
    transition: float = 0.08,
    high_gamma: float = 0.25,
    high_floor: float = 0.4,
    low_weight: float = 1.0,
    high_weight: float = 0.15,
    eps: float = 1e-3,
    complex_last_dim: bool = False,
) -> torch.Tensor:
    """Low-high frequency k-space loss.

    Low-frequency center k-space uses the original-style loss.
    High-frequency outer k-space uses a softened frequency-balanced loss.

    Intended behavior:
        - low-frequency term preserves smooth global anatomy
        - high-frequency term recovers sharper detail
        - high_weight controls how much detail/noise is injected
    """
    if not hasattr(hilo_kspace_loss, "_printed"):
        print("[DEBUG] Using HiLo k-space loss")
        print("[DEBUG] pred:", pred.shape, pred.dtype)
        print("[DEBUG] target:", target.shape, target.dtype)
        print("[DEBUG] ktraj:", ktraj.shape, ktraj.dtype)
        print("[DEBUG] low_cut:", low_cut)
        print("[DEBUG] transition:", transition)
        print("[DEBUG] high_weight:", high_weight)
        hilo_kspace_loss._printed = True

    error, radius = _kspace_error_and_radius(
        pred=pred,
        target=target,
        ktraj=ktraj,
        complex_last_dim=complex_last_dim,
    )

    # Soft masks:
    # low_mask is high near center k-space.
    # high_mask is high near outer k-space.
    high_mask = torch.sigmoid((radius - low_cut) / transition)
    low_mask = 1.0 - high_mask

    while low_mask.ndim < error.ndim:
        low_mask = low_mask.unsqueeze(0)
        high_mask = high_mask.unsqueeze(0)

    loss_type = loss_type.lower()


def _expand_radial_weight_to_error(weight: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """Broadcast a radial k-space weight/mask to match the residual tensor."""
    weight = weight.to(device=error.device)

    if torch.is_complex(error):
        weight = weight.to(dtype=error.real.dtype)
    else:
        weight = weight.to(dtype=error.dtype)

    while weight.ndim < error.ndim:
        weight = weight.unsqueeze(0)

    return weight


def _masked_mean(
    value: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Mean of ``value`` inside a soft radial mask."""
    mask = _expand_radial_weight_to_error(mask, value).expand_as(value)
    return (mask * value).sum() / mask.sum().clamp_min(eps)


def _global_target_rms(
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """One scan-window scale shared by every radial band.

    A single scale is intentional. Per-band RMS normalization made weak outer
    k-space bands numerically comparable to central k-space and could turn a
    nominally small mid/high curriculum weight into a very large gradient.
    """
    target_mag = torch.abs(target).to(torch.float32)
    return torch.sqrt(torch.mean(target_mag.square()) + eps**2).clamp_min(eps)


def _paper_perp_phase_term(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-sample perpendicular phase term from Terpstra et al. (2022)."""
    if not (torch.is_complex(pred) and torch.is_complex(target)):
        return torch.zeros_like(torch.abs(pred - target), dtype=torch.float32)

    pred_mag = torch.abs(pred).to(torch.float32)
    target_mag = torch.abs(target).to(torch.float32)
    cross = torch.abs(
        pred.real.to(torch.float32) * target.imag.to(torch.float32)
        - pred.imag.to(torch.float32) * target.real.to(torch.float32)
    )
    perp = cross / pred_mag.clamp_min(eps)
    dot = (
        pred.real.to(torch.float32) * target.real.to(torch.float32)
        + pred.imag.to(torch.float32) * target.imag.to(torch.float32)
    )
    return torch.where(dot >= 0, perp, 2.0 * target_mag - perp).clamp_min(0.0)


def _estimate_outer_noise_power(
    target: torch.Tensor,
    radius: torch.Tensor,
    radius_start: float = 0.90,
    quantile: float = 0.50,
    min_samples: int = 32,
) -> torch.Tensor:
    """Per-coil outer-k-space power used only for confidence gating."""
    power = torch.abs(target).to(torch.float32).square()
    radius = radius.to(device=power.device, dtype=power.dtype)
    outer = radius >= float(radius_start)
    if int(outer.sum().item()) < int(min_samples):
        k = min(
            radius.numel(),
            max(int(min_samples), int(round(0.10 * radius.numel()))),
        )
        idx = torch.topk(radius, k=k, largest=True).indices
        selected = power[..., idx]
    else:
        selected = power[..., outer]
    q = float(max(0.0, min(1.0, quantile)))
    return torch.quantile(selected, q=q, dim=-1, keepdim=True).clamp_min(1e-12)


def _signal_excess_gate(
    target: torch.Tensor,
    noise_power: torch.Tensor,
    gamma: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Confidence that measured high-frequency power exceeds the noise floor."""
    power = torch.abs(target).to(torch.float32).square()
    excess = (power - noise_power).clamp_min(0.0)
    gate = excess / (power + noise_power + eps)
    return gate.clamp(0.0, 1.0).pow(float(max(gamma, 0.0)))


def _sample_radial_profile_at_radius(
    profile: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    p = torch.as_tensor(profile, device=radius.device, dtype=radius.dtype).reshape(-1)
    if p.numel() < 2:
        return torch.ones_like(radius)
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    pos = radius.clamp(0.0, 1.0) * float(p.numel() - 1)
    lo = torch.floor(pos).long().clamp(0, p.numel() - 1)
    hi = (lo + 1).clamp(0, p.numel() - 1)
    frac = pos - lo.to(pos.dtype)
    return p[lo] * (1.0 - frac) + p[hi] * frac


def _apply_role_gate(
    mask: torch.Tensor,
    radius: torch.Tensor,
    profile: Optional[torch.Tensor],
    floor: float,
) -> torch.Tensor:
    if profile is None:
        return mask
    floor = float(max(0.0, min(1.0, floor)))
    confidence = _sample_radial_profile_at_radius(profile, radius)
    return mask * (floor + (1.0 - floor) * confidence)


def radial_curriculum_kspace_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ktraj: torch.Tensor,
    loss_type: str = "l2",
    cut1: float = 0.38,
    cut2: float = 0.64,
    cut3: float = 0.88,
    transition: float = 0.035,
    low_weight: float = 0.72,
    mid_low_weight: float = 0.23,
    mid_high_weight: float = 0.045,
    high_weight: float = 0.005,
    high_gamma: float = 1.0,
    high_floor: float = 0.10,
    low_loss_type: str = "l2",
    mid_low_loss_type: str = "l1",
    mid_high_loss_type: str = "huber",
    high_loss_type: str = "charbonnier",
    normalize_stage_weights: bool = True,
    band_normalization: str = "global_weighted",
    eps: float = 1e-3,
    complex_last_dim: bool = False,
    return_components: bool = False,
    role_profiles: Optional[dict] = None,
    role_floors: Optional[dict] = None,
    band_objectives: Optional[dict] = None,
):
    """Stabilized four-regime curriculum with a global data-consistency anchor.

    The key rule is that outer bands are NEVER independently renormalized.
    Every band uses the same target scale and a single physical-mask denominator.
    Tissue/SNR gates only attenuate a band's numerator, so a gate actually lowers
    its optimization pressure instead of being cancelled by re-normalization.

    LOW:      complex L2 + very small perpendicular auxiliary.
    MID-LOW:  L1 on globally scaled complex residuals.
    MID-HIGH: Huber on the same globally scaled residuals.
    HIGH:     Charbonnier on the same scale, attenuated by detail/SNR/radial gates.

    A full-k-space complex L2 term remains active at every epoch, preventing the
    curriculum from turning the reconstruction into an edge/high-pass solution.
    """
    if not (0.0 <= cut1 < cut2 < cut3 <= 1.0):
        raise ValueError(
            f"Radial cuts must satisfy 0 <= CUT1 < CUT2 < CUT3 <= 1. Got {cut1}, {cut2}, {cut3}."
        )
    if transition <= 0:
        raise ValueError("transition must be positive.")
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {pred.shape} vs {target.shape}")
    if complex_last_dim:
        raise NotImplementedError("Native complex tensors are required.")

    cfg = band_objectives or {}
    low_cfg = cfg.get("LOW", {})
    mid_high_cfg = cfg.get("MID_HIGH", {})
    high_cfg = cfg.get("HIGH", {})

    if not hasattr(radial_curriculum_kspace_loss, "_printed_debug"):
        print("[DEBUG] Using stabilized multi-band radial objective v2")
        print("[DEBUG] GLOBAL=L2 anchor; LOW=L2+small perp; ML=L1; MH=Huber; HIGH=gated Charbonnier")
        radial_curriculum_kspace_loss._printed_debug = True

    _, radius = _kspace_error_and_radius(
        pred=pred, target=target, ktraj=ktraj, complex_last_dim=False
    )
    residual = torch.abs(pred - target).to(torch.float32)
    global_scale = _global_target_rms(target, eps=max(eps, 1e-8))
    e = residual / global_scale

    # Physical frequency partition. Narrower transition reduces leakage of
    # mid/high objectives back into lower-frequency anatomy.
    above_1 = torch.sigmoid((radius - cut1) / transition)
    above_2 = torch.sigmoid((radius - cut2) / transition)
    above_3 = torch.sigmoid((radius - cut3) / transition)
    base_masks = [
        (1.0 - above_1).clamp(0.0, 1.0),
        (above_1 - above_2).clamp(0.0, 1.0),
        (above_2 - above_3).clamp(0.0, 1.0),
        above_3.clamp(0.0, 1.0),
    ]

    # Role gates attenuate auxiliary losses only. Low frequency is never
    # suppressed by tissue-role estimation because it carries global anatomy.
    gated_masks = list(base_masks)
    if role_profiles is not None:
        role_floors = role_floors or {}
        gated_masks[0] = _apply_role_gate(
            base_masks[0], radius, role_profiles.get("low"),
            role_floors.get("low", 1.0),
        )
        gated_masks[1] = _apply_role_gate(
            base_masks[1], radius, role_profiles.get("mid_low"),
            role_floors.get("mid_low", 0.75),
        )
        gated_masks[2] = _apply_role_gate(
            base_masks[2], radius, role_profiles.get("mid_high"),
            role_floors.get("mid_high", 0.40),
        )
        gated_masks[3] = _apply_role_gate(
            base_masks[3], radius, role_profiles.get("high"),
            role_floors.get("high", 0.10),
        )

    stage_weights = residual.new_tensor(
        [low_weight, mid_low_weight, mid_high_weight, high_weight]
    ).clamp_min(0.0)
    if normalize_stage_weights:
        stage_weights = stage_weights / stage_weights.sum().clamp_min(eps)

    # IMPORTANT: denominator uses ungated physical masks. Therefore role/SNR
    # gates genuinely reduce pressure instead of being normalized away.
    base_expanded = [
        _expand_radial_weight_to_error(m, residual).expand_as(residual)
        for m in base_masks
    ]
    gated_expanded = [
        _expand_radial_weight_to_error(m, residual).expand_as(residual)
        for m in gated_masks
    ]
    weighted_base = [stage_weights[i] * base_expanded[i] for i in range(4)]
    weighted_gated = [stage_weights[i] * gated_expanded[i] for i in range(4)]
    denom = sum(weighted_base).sum().clamp_min(eps)

    zero = residual.new_zeros(())

    # Full-k-space anchor: this is the safety term the v1 loss was missing.
    global_l2 = torch.sqrt(torch.mean(e.square()) + eps**2)

    # LOW: dominant quadratic fidelity; perpendicular term is only a small aux.
    low_l2 = torch.sqrt((weighted_gated[0] * e.square()).sum() / denom + eps**2)
    perp = _paper_perp_phase_term(
        pred, target, eps=float(low_cfg.get("PERP_EPS", 1e-8))
    ) / global_scale
    mag_err = torch.abs(torch.abs(pred) - torch.abs(target)).to(torch.float32) / global_scale
    low_perp = (
        (weighted_gated[0] * perp).sum() / denom
        + torch.sqrt((weighted_gated[0] * mag_err.square()).sum() / denom + eps**2)
    )
    perp_w = float(low_cfg.get("PERP_MAG_L2_WEIGHT", 0.05))
    perp_w = max(0.0, min(0.20, perp_w))
    low_component = (1.0 - perp_w) * low_l2 + perp_w * low_perp

    # MID-LOW: L1 robustness without per-band amplitude equalization.
    mid_low_component = (
        (weighted_gated[1] * e).sum() / denom
        if stage_weights[1] > 0 else zero
    )

    # MID-HIGH: Huber on one global scale, not signal-by-signal division.
    if stage_weights[2] > 0:
        delta = float(mid_high_cfg.get("HUBER_DELTA", 0.25))
        delta = max(delta, 1e-4)
        huber = F.smooth_l1_loss(
            e, torch.zeros_like(e), reduction="none", beta=delta
        )
        mid_high_component = (weighted_gated[2] * huber).sum() / denom
    else:
        mid_high_component = zero

    # HIGH: use noise only as a confidence gate. Do NOT divide residual by the
    # tiny high-frequency signal/noise magnitude; that was the v1 amplification bug.
    if stage_weights[3] > 0:
        noise_power = _estimate_outer_noise_power(
            target,
            radius,
            radius_start=float(high_cfg.get("NOISE_RADIUS_START", 0.90)),
            quantile=float(high_cfg.get("NOISE_QUANTILE", 0.50)),
            min_samples=int(high_cfg.get("MIN_NOISE_SAMPLES", 32)),
        )
        signal_gate = _signal_excess_gate(
            target,
            noise_power,
            gamma=float(high_cfg.get("SIGNAL_GATE_GAMMA", 2.0)),
            eps=max(eps, 1e-8),
        )
        radial_gate = (
            float(high_cfg.get("RADIAL_FLOOR", 0.10))
            + (1.0 - float(high_cfg.get("RADIAL_FLOOR", 0.10)))
            * radius.pow(float(high_cfg.get("RADIAL_GAMMA", 1.0)))
        )
        radial_gate = _expand_radial_weight_to_error(radial_gate, residual).expand_as(residual)
        high_mask = weighted_gated[3] * signal_gate * radial_gate
        c_eps = float(high_cfg.get("CHARBONNIER_EPS", 0.02))
        charb = torch.sqrt(e.square() + c_eps**2) - c_eps
        high_component = (high_mask * charb).sum() / denom
        high_gate_mean = signal_gate.mean().detach()
        noise_mean = noise_power.mean().detach()
    else:
        high_component = zero
        high_gate_mean = zero.detach()
        noise_mean = zero.detach()

    curriculum_loss = low_component + mid_low_component + mid_high_component + high_component
    global_dc_weight = float(cfg.get("GLOBAL_DC_WEIGHT", 0.70))
    curriculum_weight = float(cfg.get("CURRICULUM_AUX_WEIGHT", 0.30))
    ws = max(global_dc_weight + curriculum_weight, 1e-12)
    global_dc_weight /= ws
    curriculum_weight /= ws
    total_loss = global_dc_weight * global_l2 + curriculum_weight * curriculum_loss

    if not return_components:
        return total_loss

    diagnostics = {
        "loss_global_dc": global_l2.detach(),
        "loss_curriculum_aux": curriculum_loss.detach(),
        "loss_low": low_component,
        "loss_mid_low": mid_low_component,
        "loss_mid_high": mid_high_component,
        "loss_high": high_component,
        "loss_low_l2": low_l2.detach(),
        "loss_low_perp_aux": low_perp.detach(),
        "loss_mid_low_l1": mid_low_component.detach(),
        "loss_mid_low_l2": zero.detach(),
        "noise_power_outer": noise_mean,
        "high_signal_gate_mean": high_gate_mean,
        "weighted_low": curriculum_weight * low_component.detach(),
        "weighted_mid_low": curriculum_weight * mid_low_component.detach(),
        "weighted_mid_high": curriculum_weight * mid_high_component.detach(),
        "weighted_high": curriculum_weight * high_component.detach(),
        "weight_low": stage_weights[0],
        "weight_mid_low": stage_weights[1],
        "weight_mid_high": stage_weights[2],
        "weight_high": stage_weights[3],
        "cut1": residual.new_tensor(float(cut1)),
        "cut2": residual.new_tensor(float(cut2)),
        "cut3": residual.new_tensor(float(cut3)),
        "global_target_rms": global_scale.detach(),
    }
    return total_loss, diagnostics

def l1_loss(
    ref: torch.Tensor,
    pred: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    weighted: bool = False,
) -> torch.Tensor:
    """Mean absolute error, optionally weighted by temporal std."""
    W = _get_weight(ref, weight, weighted)
    return torch.mean(torch.abs(W * (ref - pred)))


def l2_loss(
    ref: torch.Tensor,
    pred: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    weighted: bool = False,
) -> torch.Tensor:
    """Root-mean-square error, optionally weighted."""
    W = _get_weight(ref, weight, weighted)
    diff = W * (ref - pred)
    return torch.sqrt(torch.mean(torch.abs(diff) ** 2))


def relative_l2_loss(
    ref: torch.Tensor,
    pred: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    weighted: bool = False,
) -> torch.Tensor:
    """Relative L2 loss: ||ref - pred||² / ||ref||²."""
    W = _get_weight(ref, weight, weighted)
    diff = W * (ref - pred)
    num = torch.abs(diff) ** 2
    denom = torch.abs(ref) ** 2
    return torch.sqrt(torch.mean(num / (denom + 1e-6)))


def perp_loss(
    ref: torch.Tensor,
    pred: torch.Tensor,
    weighted: bool = False,
) -> torch.Tensor:
    """Complex perpendicular loss.

    Penalizes angular/perpendicular mismatch between two complex signals.
    """
    assert ref.is_complex() and pred.is_complex()

    W = calc_weight(ref) if weighted else 1.0

    numerator = torch.abs(
        W * pred.real * ref.imag - W * pred.imag * ref.real
    )
    denom = torch.abs(W * ref) + 1e-12

    P = numerator / denom
    M = torch.abs(torch.abs(W * ref) - torch.abs(W * pred))

    return torch.mean(P + M)


# ---------------------------------------------------------------------------
# Regularisation losses
# ---------------------------------------------------------------------------

def vicreg_loss(
    z_batch: torch.Tensor,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    tv_weight: float = 0.0,
    dt: float = 1.0,
) -> torch.Tensor:
    """VICReg temporal regularisation.

    Encourages variance in the temporal latent representation while
    penalising covariance/decorrelation and optionally imposing temporal TV.

    Args:
        z_batch: [B, D] batch of temporal latent vectors.
        var_weight: Weight for variance term.
        cov_weight: Weight for covariance term.
        tv_weight: Weight for temporal-TV term.
        dt: Time step for TV denominator.

    Returns:
        Scalar regularisation loss.
    """
    z = z_batch - z_batch.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)

    # Variance: encourage std >= 1.
    var_loss = torch.mean(F.relu(1.0 - std))

    # Covariance: penalize off-diagonal correlations.
    N, D = z.shape
    cov = (z.T @ z) / max(N - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / D

    loss = var_weight * var_loss + cov_weight * cov_loss

    # Temporal TV, optional.
    if tv_weight > 0.0 and N > 1:
        dz = torch.diff(z, dim=0) / dt
        temporal_tv = torch.mean(torch.abs(dz))
        loss = loss + tv_weight * temporal_tv

    return loss


def latent_kl_tv_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = 1e-4,
    tv_weight: float = 1e-3,
    dt: float = 1.0,
) -> torch.Tensor:
    """KL + temporal-TV regularization for learnable temporal latents.

    Args:
        mu: [T, D] latent means.
        logvar: [T, D] latent log-variances.
        kl_weight: Weight for KL(q(z|t) || N(0, I)).
        tv_weight: Weight for temporal TV on mu(t).
        dt: Temporal spacing.

    Returns:
        Scalar regularization loss.
    """
    kl = -0.5 * torch.mean(
        1.0 + logvar - mu.pow(2) - logvar.exp()
    )

    if mu.shape[0] > 1:
        temporal_tv = torch.mean(torch.abs(torch.diff(mu, dim=0) / dt))
    else:
        temporal_tv = torch.tensor(0.0, device=mu.device, dtype=mu.dtype)

    return kl_weight * kl + tv_weight * temporal_tv


def tv_loss(x: torch.Tensor, dims: list) -> torch.Tensor:
    """Total variation loss along specified dimensions."""
    total_tv = 0.0

    for d in dims:
        diff = torch.diff(x, dim=d)
        total_tv = total_tv + torch.mean(torch.abs(diff))

    return total_tv


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def psnr(ref: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Peak Signal-to-Noise Ratio."""
    max_val = torch.max(torch.abs(ref))
    mse = l2_loss(ref, pred) ** 2

    return 20 * torch.log10(max_val / torch.sqrt(mse + 1e-12))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def calc_weight(ref: torch.Tensor) -> torch.Tensor:
    """Per-voxel weight based on temporal standard deviation."""
    std_t = torch.std(ref, dim=2, keepdim=True).abs()

    return std_t.expand_as(ref)


def _get_weight(
    ref: torch.Tensor,
    weight: Optional[torch.Tensor],
    weighted: bool,
):
    """Resolve weight tensor for loss functions."""
    if weighted:
        return weight if weight is not None else calc_weight(ref)

    return 1.0