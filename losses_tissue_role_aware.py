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


def _masked_radial_loss(
    error: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str = "l2",
    eps: float = 1e-3,
) -> torch.Tensor:
    """Compute the mean loss inside one soft radial k-space band."""

    abs_error = torch.abs(error)

    mask = _expand_radial_weight_to_error(
        mask,
        abs_error,
    )

    # Important: include every coil/batch element in the denominator.
    mask = mask.expand_as(abs_error)

    denom = mask.sum().clamp_min(eps)
    loss_type = loss_type.lower()

    if loss_type == "l2":
        squared_error = mask * abs_error.square()

        return torch.sqrt(
            squared_error.sum() / denom + eps**2
        )

    if loss_type == "l1":
        return (
            mask * abs_error
        ).sum() / denom

    if loss_type in ("charbonnier", "charb"):
        robust_error = torch.sqrt(
            abs_error.square() + eps**2
        )

        return (
            mask * robust_error
        ).sum() / denom

    if loss_type == "hdr":
        compressed_error = torch.log1p(
            abs_error / eps
        )

        return (
            mask * compressed_error
        ).sum() / denom

    raise ValueError(
        f"Unknown masked radial loss_type={loss_type!r}. "
        "Expected 'l1', 'l2', 'charbonnier', or 'hdr'."
    )





def _sample_radial_profile_at_radius(
    profile: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    """Linearly sample a 1-D [0,1] radial profile at arbitrary radii.

    The profile is expected to encode a confidence/gating value rather than
    probability mass. Values are clipped to [0, 1].
    """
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
    """Modulate a radial band by scan-specific anatomical role confidence.

    floor preserves a minimum amount of the original radial objective, so a
    noisy scout-derived profile can never completely remove data fidelity.
    """
    if profile is None:
        return mask
    floor = float(max(0.0, min(1.0, floor)))
    confidence = _sample_radial_profile_at_radius(profile, radius)
    gate = floor + (1.0 - floor) * confidence
    return mask * gate


def radial_curriculum_kspace_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ktraj: torch.Tensor,
    loss_type: str = "l2",
    cut1: float = 0.38,
    cut2: float = 0.64,
    cut3: float = 0.88,
    transition: float = 0.05,
    low_weight: float = 0.55,
    mid_low_weight: float = 0.30,
    mid_high_weight: float = 0.145,
    high_weight: float = 0.005,
    high_gamma: float = 1.0,
    high_floor: float = 0.20,
    low_loss_type: str = "l2",
    mid_low_loss_type: str = "charbonnier",
    mid_high_loss_type: str = "charbonnier",
    high_loss_type: str = "charbonnier",
    normalize_stage_weights: bool = True,
    band_normalization: str = "historical_per_band",
    eps: float = 1e-3,
    complex_last_dim: bool = False,
    return_components: bool = False,
    role_profiles: Optional[dict] = None,
    role_floors: Optional[dict] = None,
):
    """True multi-loss radial curriculum used across Experiments A--D.

    The same k-space residual is split into four soft radial regions, but each
    region uses a loss chosen for its anatomical role:

    low:
        Original pipeline-style L2/RMSE. This establishes broad anatomy,
        overall signal behavior, and tissue contrast.

    mid-low:
        Charbonnier by default. This robust term recovers internal tissue
        structure without allowing isolated residuals to dominate.

    mid-high:
        Charbonnier by default. This introduces controlled boundary detail.

    high:
        A weak radially weighted Charbonnier term. This is activated only in
        the final stage and acts as fine-detail refinement.

    Curriculum stages do not replace the entire reconstruction objective with
    an unrelated loss. Instead, they progressively activate these distinct
    band-specific objectives. This is the intended radial multi-loss design.
    """
    if not (0.0 <= cut1 < cut2 < cut3 <= 1.0):
        raise ValueError(
            "Radial cuts must satisfy 0 <= CUT1 < CUT2 < CUT3 <= 1. "
            f"Got CUT1={cut1}, CUT2={cut2}, CUT3={cut3}."
        )
    if transition <= 0:
        raise ValueError("transition must be positive.")

    if not hasattr(radial_curriculum_kspace_loss, "_printed_debug"):
        print("[DEBUG] Using true multi-loss radial curriculum")
        print(
            "[DEBUG] band losses: "
            f"low={low_loss_type}, "
            f"mid_low={mid_low_loss_type}, "
            f"mid_high={mid_high_loss_type}, "
            f"high={high_loss_type}+radial_weight"
        )
        radial_curriculum_kspace_loss._printed_debug = True

    error, radius = _kspace_error_and_radius(
        pred=pred,
        target=target,
        ktraj=ktraj,
        complex_last_dim=complex_last_dim,
    )

    # Soft cumulative boundaries with partition-of-unity masks.
    above_1 = torch.sigmoid((radius - cut1) / transition)
    above_2 = torch.sigmoid((radius - cut2) / transition)
    above_3 = torch.sigmoid((radius - cut3) / transition)

    low_mask = (1.0 - above_1).clamp(0.0, 1.0)
    mid_low_mask = (above_1 - above_2).clamp(0.0, 1.0)
    mid_high_mask = (above_2 - above_3).clamp(0.0, 1.0)
    high_mask = above_3.clamp(0.0, 1.0)

    # Optional role-aware gates. Radius still defines the spatial-frequency
    # ordering, while scan-specific anatomy/detail confidence determines how
    # strongly each sample participates inside its physically valid band.
    # This prevents an outer-k-space sample that is noise-dominated from
    # receiving the same refinement pressure as a detail-rich outer sample.
    if role_profiles is not None:
        role_floors = role_floors or {}
        low_mask = _apply_role_gate(
            low_mask, radius, role_profiles.get("low"),
            role_floors.get("low", 0.75),
        )
        mid_low_mask = _apply_role_gate(
            mid_low_mask, radius, role_profiles.get("mid_low"),
            role_floors.get("mid_low", 0.50),
        )
        mid_high_mask = _apply_role_gate(
            mid_high_mask, radius, role_profiles.get("mid_high"),
            role_floors.get("mid_high", 0.25),
        )
        high_mask = _apply_role_gate(
            high_mask, radius, role_profiles.get("high"),
            role_floors.get("high", 0.05),
        )

    stage_weights = error.new_tensor(
        [low_weight, mid_low_weight, mid_high_weight, high_weight]
    ).clamp_min(0.0)

    zero = error.new_zeros(())

    # 1. Broad anatomy: original pipeline-style loss in central k-space.
    low_component = (
        _masked_radial_loss(
            error=error,
            mask=low_mask,
            loss_type=low_loss_type,
            eps=eps,
        )
        if stage_weights[0] > 0
        else zero
    )

    # 2. Internal structure: robust mid-low objective.
    mid_low_component = (
        _masked_radial_loss(
            error=error,
            mask=mid_low_mask,
            loss_type=mid_low_loss_type,
            eps=eps,
        )
        if stage_weights[1] > 0
        else zero
    )

    # 3. Boundary detail: robust mid-high objective.
    mid_high_component = (
        _masked_radial_loss(
            error=error,
            mask=mid_high_mask,
            loss_type=mid_high_loss_type,
            eps=eps,
        )
        if stage_weights[2] > 0
        else zero
    )

    # 4. Fine detail: weak outer-frequency objective with an additional
    # radial emphasis inside only the high band.
    if stage_weights[3] > 0:
        high_radial_weight = (
            high_floor
            + (1.0 - high_floor) * radius.pow(high_gamma)
        )
        high_mask_weighted = high_mask * high_radial_weight
        high_component = _masked_radial_loss(
            error=error,
            mask=high_mask_weighted,
            loss_type=high_loss_type,
            eps=eps,
        )
    else:
        high_component = zero

    components = torch.stack(
        [
            low_component,
            mid_low_component,
            mid_high_component,
            high_component,
        ]
    )

    weighted_components = stage_weights * components
    total_loss = weighted_components.sum()

    # Historical RCL formulation:
    # (lambda_L L_L + lambda_ML L_ML + lambda_MH L_MH + lambda_H L_H)
    # / sum(lambda).
    if normalize_stage_weights:
        total_loss = total_loss / stage_weights.sum().clamp_min(eps)

    if not return_components:
        return total_loss

    diagnostics = {
        "loss_low": low_component,
        "loss_mid_low": mid_low_component,
        "loss_mid_high": mid_high_component,
        "loss_high": high_component,
        "weighted_low": (
            stage_weights[0] * low_component
            / stage_weights.sum().clamp_min(eps)
        ),
        "weighted_mid_low": (
            stage_weights[1] * mid_low_component
            / stage_weights.sum().clamp_min(eps)
        ),
        "weighted_mid_high": (
            stage_weights[2] * mid_high_component
            / stage_weights.sum().clamp_min(eps)
        ),
        "weighted_high": (
            stage_weights[3] * high_component
            / stage_weights.sum().clamp_min(eps)
        ),
        "weight_low": stage_weights[0],
        "weight_mid_low": stage_weights[1],
        "weight_mid_high": stage_weights[2],
        "weight_high": stage_weights[3],
        "cut1": error.new_tensor(float(cut1)),
        "cut2": error.new_tensor(float(cut2)),
        "cut3": error.new_tensor(float(cut3)),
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