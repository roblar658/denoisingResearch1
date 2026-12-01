"""
Mathematically Extended Rudin-Osher-Fatemi (ROF) Denoising Suite.

Implements key variational, statistical, and spectral extensions over classical ROF:
  1. Kurtosis-Calibrated MAD Estimator (quantile tail-ratio Q90/Q50 calibration)
     to prevent Morozov lambda-explosion on platykurtic noise (e.g., Uniform)
     and under-smoothing on leptokurtic noise (e.g., Laplace).
  2. Osher-Burger-Goldfarb-Xu-Yin Bregman Iteration with Morozov discrepancy
     stopping & sub-step interpolation to eliminate ROF contrast loss.
  3. Chambolle-Pock Primal-Dual TV-L1 + Adaptive Switching Rank-Order Filter
     for heavy-tailed impulse (Salt & Pepper) noise.
  4. Automatic 2D FFT Spectral Notch Pre-filter (integral-image background +
     MAD z-score spike detection) for periodic sinusoidal interference.
  5. Homomorphic Log-Domain ROF with mean-preserving back-transform for
     multiplicative Speckle noise.
  6. Generalized Anscombe VST + Makitalo-Foi unbiased algebraic inverse for
     signal-dependent Poisson shot noise.
  7. Second-Order Total Generalized Variation (TGV^2) primal-dual solver to
     eliminate staircasing on smooth ramps/gradients.
  8. Blind Adaptive Auto-Dispatcher (`adaptive_rof_denoise`) that automatically
     identifies the dominant noise regime without labels and selects the
     mathematically optimal solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

from rof_denoise import (
    _compute_divergence_inplace,
    _compute_gradient_inplace,
    estimate_noise_std,
    rof_denoise,
    rof_denoise_autotune,
)


REGIME_LABELS = {
    "bregman_calibrated_rof": "Bregman-ROF (Kalibrert)",
    "impulse_tv_l1": "Switch-Median + TV-L1",
    "spectral_notch_rof": "FFT Notch + Bregman-ROF",
    "homomorphic_speckle": "Homomorfisk Log-ROF",
    "anscombe_poisson": "Anscombe VST + ROF",
    "tgv2": "2. ordens TGV",
}


@dataclass
class AdaptiveResult:
    """Telemetry returned by the adaptive improved ROF solver."""
    regime: str
    regime_label: str
    estimated_std: float
    effective_weight: float
    steps: int
    converged: bool
    weight_history: List[float] = field(default_factory=list)
    residual_history: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fast 2D helper operators (O(1) integral-image box filter & 3x3 median)
# ---------------------------------------------------------------------------

def _box_mean_2d(arr: np.ndarray, radius: int = 5) -> np.ndarray:
    """O(1) per-pixel 2D box mean via summed-area table (integral image)."""
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.float64, copy=False), radius, mode="reflect")
    sat = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    sat = np.cumsum(np.cumsum(sat, axis=0), axis=1)
    h, w = arr.shape
    out = (sat[k:k + h, k:k + w] - sat[:h, k:k + w] - sat[k:k + h, :w] + sat[:h, :w]) / float(k * k)
    return out.astype(arr.dtype, copy=False)


def _median_3x3(arr2d: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 spatial median filter with edge padding."""
    p = np.pad(arr2d, 1, mode="edge")
    stack = np.stack([
        p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
        p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
    ], axis=0)
    return np.median(stack, axis=0).astype(arr2d.dtype, copy=False)


def _immerkaer_laplacian(arr2d: np.ndarray) -> np.ndarray:
    """Normalized Immerkaer 3x3 high-pass Laplacian (L2 norm = 1)."""
    return (
        arr2d[:-2, :-2] - 2.0 * arr2d[:-2, 1:-1] + arr2d[:-2, 2:]
        - 2.0 * arr2d[1:-1, :-2] + 4.0 * arr2d[1:-1, 1:-1] - 2.0 * arr2d[1:-1, 2:]
        + arr2d[2:, :-2] - 2.0 * arr2d[2:, 1:-1] + arr2d[2:, 2:]
    ) / np.float32(6.0)


# ---------------------------------------------------------------------------
# 1. Kurtosis-Calibrated Noise Estimator
# ---------------------------------------------------------------------------

def estimate_noise_std_calibrated(img: np.ndarray) -> float:
    """
    Robust quantile tail-ratio (Q90/Q50) kurtosis-calibrated Immerkaer MAD
    noise standard deviation estimator.

    Corrects platykurtic over-estimation (e.g., Uniform noise) and leptokurtic
    under-estimation (e.g., Laplace noise) relative to the Gaussian baseline.
    """
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        return float(np.mean([estimate_noise_std_calibrated(arr[..., c]) for c in range(arr.shape[2])]))
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"Expected 2D/3D image >= 3x3, got shape {arr.shape}")

    abs_lap = np.abs(_immerkaer_laplacian(arr))
    q50, q90 = np.percentile(abs_lap, [50.0, 90.0])
    if q50 < 1e-8:
        return 0.0

    # Gaussian |Z| reference ratio Q90 / Q50 = 1.64485 / 0.67449 ~= 2.44 (with mild edge tail ~2.47)
    tail_ratio = float(q90 / q50)
    cal = float(np.clip(1.0 + 0.50 * (tail_ratio - 2.47), 0.92, 1.06))
    return float((q50 / 0.67448975) * cal)


# ---------------------------------------------------------------------------
# 2. Osher-Burger-Goldfarb-Xu-Yin Bregman Iteration with Discrepancy Stopping
# ---------------------------------------------------------------------------

def bregman_rof_denoise(
    noisy_img: np.ndarray,
    bregman_mult: float = 3.4,
    max_steps: int = 6,
    inner_iters: int = 45,
    target_std: float | None = None,
) -> Tuple[np.ndarray, AdaptiveResult]:
    """
    Contrast-preserving Bregman Iteration for ROF denoising with Morozov
    discrepancy stopping:
        u^k = ROF(f + v^{k-1}, lambda_B),   v^k = v^{k-1} + f - u^k
    Stops as soon as RMS(f - u^k) <= target_std, interpolating smoothly between
    the bracketing Bregman iterates to eliminate contrast loss without noise leak.
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = orig.astype(np.float32, copy=False)

    if arr.ndim == 3:
        out = np.empty(arr.shape, dtype=orig_dtype)
        channel_res = []
        for c in range(arr.shape[2]):
            ch_u, ch_info = bregman_rof_denoise(
                arr[..., c],
                bregman_mult=bregman_mult,
                max_steps=max_steps,
                inner_iters=inner_iters,
                target_std=target_std,
            )
            out[..., c] = ch_u
            channel_res.append(ch_info)

        min_len = min(len(r.residual_history) for r in channel_res)
        return out, AdaptiveResult(
            regime="bregman_calibrated_rof",
            regime_label=REGIME_LABELS["bregman_calibrated_rof"],
            estimated_std=float(np.mean([r.estimated_std for r in channel_res])),
            effective_weight=float(np.mean([r.effective_weight for r in channel_res])),
            steps=int(round(float(np.mean([r.steps for r in channel_res])))),
            converged=all(r.converged for r in channel_res),
            weight_history=[
                float(np.mean([r.weight_history[i] for r in channel_res])) for i in range(min_len)
            ],
            residual_history=[
                float(np.mean([r.residual_history[i] for r in channel_res])) for i in range(min_len)
            ],
        )

    est = float(estimate_noise_std_calibrated(arr) if target_std is None else target_std)
    if est < 1e-7:
        return orig.astype(orig_dtype, copy=True), AdaptiveResult(
            regime="bregman_calibrated_rof",
            regime_label=REGIME_LABELS["bregman_calibrated_rof"],
            estimated_std=0.0,
            effective_weight=0.0,
            steps=0,
            converged=True,
            weight_history=[0.0],
            residual_history=[0.0],
        )

    w_breg = float(bregman_mult * est)
    v = np.zeros_like(arr)
    u_prev = arr.copy()
    res_prev = 0.0
    w_hist: List[float] = []
    r_hist: List[float] = []
    converged = False

    u_final = u_prev
    for k in range(max_steps):
        u = rof_denoise(arr + v, weight=w_breg, n_iter=inner_iters, tol=1e-4)
        res = float(np.sqrt(np.mean((arr - u) ** 2)))
        eff_w = w_breg / float(k + 1)
        w_hist.append(eff_w)
        r_hist.append(res)

        if k > 0 and res <= est:
            if res_prev > res + 1e-8:
                alpha = float(np.clip((res_prev - est) / (res_prev - res), 0.0, 1.0))
                u_final = (np.float32(1.0 - alpha) * u_prev + np.float32(alpha) * u)
                r_hist[-1] = est
            else:
                u_final = u
            converged = True
            break

        v = v + (arr - u)
        u_prev = u
        res_prev = res
        u_final = u

    u_final = np.clip(u_final, 0.0, 1.0)
    return u_final.astype(orig_dtype, copy=False), AdaptiveResult(
        regime="bregman_calibrated_rof",
        regime_label=REGIME_LABELS["bregman_calibrated_rof"],
        estimated_std=est,
        effective_weight=w_hist[-1] if w_hist else w_breg,
        steps=len(w_hist),
        converged=converged,
        weight_history=w_hist,
        residual_history=r_hist,
    )


# ---------------------------------------------------------------------------
# 3. Chambolle-Pock Primal-Dual TV-L1 + Switching Median for Impulse Noise
# ---------------------------------------------------------------------------

def tv_l1_denoise(
    noisy_img: np.ndarray,
    weight: float = 0.5,
    n_iter: int = 60,
) -> np.ndarray:
    """
    Chambolle-Pock Primal-Dual Hybrid Gradient (PDHG) solver for TV-L1:
        min_u  ||u - f||_1 + weight * ||grad(u)||_1
    Mathematically robust against impulse and heavy-tailed outlier noise.
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = orig.astype(np.float32, copy=False)

    if arr.ndim == 3:
        out = np.empty(arr.shape, dtype=orig_dtype)
        for c in range(arr.shape[2]):
            out[..., c] = tv_l1_denoise(arr[..., c], weight=weight, n_iter=n_iter)
        return out

    if weight <= 0:
        return orig.astype(orig_dtype, copy=True)

    f = arr
    u = f.copy()
    u_bar = f.copy()
    u_prev = np.empty_like(f)
    px = np.zeros_like(f)
    py = np.zeros_like(f)
    gx = np.empty_like(f)
    gy = np.empty_like(f)
    div_p = np.empty_like(f)
    norm = np.empty_like(f)
    diff = np.empty_like(f)

    # Step sizes satisfy tau * sigma * ||grad||^2 <= 0.25 * 0.45 * 8 = 0.90 < 1
    tau = np.float32(0.25)
    sigma = np.float32(0.45)
    w_t = np.float32(max(weight, 1e-5))
    one_t = np.float32(1.0)
    zero_t = np.float32(0.0)

    for _ in range(n_iter):
        # Dual ascent + L-infinity ball projection |p| <= weight
        _compute_gradient_inplace(u_bar, gx, gy)
        np.multiply(gx, sigma, out=gx)
        np.add(px, gx, out=px)
        np.multiply(gy, sigma, out=gy)
        np.add(py, gy, out=py)

        np.multiply(px, px, out=norm)
        np.multiply(py, py, out=div_p)
        np.add(norm, div_p, out=norm)
        np.sqrt(norm, out=norm)
        np.divide(norm, w_t, out=norm)
        np.maximum(norm, one_t, out=norm)
        np.divide(px, norm, out=px)
        np.divide(py, norm, out=py)

        # Primal descent + proximal operator of tau * ||u - f||_1 (soft thresholding)
        _compute_divergence_inplace(px, py, div_p)
        np.copyto(u_prev, u)
        np.multiply(div_p, tau, out=div_p)
        np.add(u, div_p, out=u)
        np.subtract(u, f, out=diff)

        # Prox: f + sign(diff) * max(|diff| - tau, 0)
        np.abs(diff, out=norm)
        np.subtract(norm, tau, out=norm)
        np.maximum(norm, zero_t, out=norm)
        np.sign(diff, out=diff)
        np.multiply(diff, norm, out=diff)
        np.add(f, diff, out=u)

        # Extrapolation u_bar = 2*u - u_prev
        np.subtract(u, u_prev, out=u_bar)
        np.add(u, u_bar, out=u_bar)

    return u.astype(orig_dtype, copy=False)


def impulse_tv_l1_denoise(noisy_img: np.ndarray) -> Tuple[np.ndarray, AdaptiveResult]:
    """
    Two-stage impulse restoration:
      1. Adaptive switching 3x3 median restoring ONLY detected saturated impulse
         pixels (leaving uncorrupted pixels 100% untouched).
      2. Chambolle-Pock TV-L1 polish if residual heavy-tailed noise remains.
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = orig.astype(np.float32, copy=True)

    is_3d = arr.ndim == 3
    channels = arr.shape[2] if is_3d else 1
    out = np.empty_like(arr)
    est_before = estimate_noise_std(arr)
    w_used_list: List[float] = []
    res_hist_list: List[List[float]] = []

    for c in range(channels):
        ch = arr[..., c] if is_3d else arr
        # Pass 1: switching median on extreme outliers
        med1 = _median_3x3(ch)
        is_imp1 = ((ch <= 0.015) | (ch >= 0.985)) & (np.abs(ch - med1) > 0.12)
        cleaned = np.where(is_imp1, med1, ch)
        r1 = float(np.sqrt(np.mean((ch - cleaned) ** 2)))

        # Pass 2: handle adjacent impulse clusters
        med2 = _median_3x3(cleaned)
        is_imp2 = ((cleaned <= 0.015) | (cleaned >= 0.985)) & (np.abs(cleaned - med2) > 0.15)
        cleaned = np.where(is_imp2, med2, cleaned)
        r2 = float(np.sqrt(np.mean((ch - cleaned) ** 2)))

        # Stage 2: TV-L1 variational refinement when residual noise exists
        res_est = estimate_noise_std(cleaned)
        if res_est > 0.008:
            w_l1 = float(np.clip(2.5 * res_est, 0.15, 0.45))
            cleaned = tv_l1_denoise(cleaned, weight=w_l1, n_iter=35)
        else:
            w_l1 = 0.0
        r3 = float(np.sqrt(np.mean((ch - cleaned) ** 2)))

        w_used_list.append(w_l1)
        res_hist_list.append([r1, r2, r3])
        if is_3d:
            out[..., c] = cleaned
        else:
            out = cleaned

    out = np.clip(out, 0.0, 1.0)
    avg_res_hist = [float(np.mean([rh[i] for rh in res_hist_list])) for i in range(3)]
    w_eff = float(np.mean(w_used_list))
    return out.astype(orig_dtype, copy=False), AdaptiveResult(
        regime="impulse_tv_l1",
        regime_label=REGIME_LABELS["impulse_tv_l1"],
        estimated_std=est_before,
        effective_weight=w_eff,
        steps=3,
        converged=True,
        weight_history=[w_eff, w_eff, w_eff],
        residual_history=avg_res_hist,
    )


# ---------------------------------------------------------------------------
# 4. Automatic 2D FFT Spectral Notch Pre-filter (Periodic Interference)
# ---------------------------------------------------------------------------

def spectral_notch_prefilter(img: np.ndarray, z_thresh: float = 7.0) -> Tuple[np.ndarray, bool]:
    """
    Detect sharp off-DC sinusoidal interference peaks in the 2D log-magnitude
    FFT spectrum and attenuate them using smooth Gaussian notches.
    """
    arr = np.asarray(img, dtype=np.float32)
    is_3d = arr.ndim == 3
    gray = arr.mean(axis=2) if is_3d else arr
    h, w = gray.shape
    cy, cx = h // 2, w // 2

    if h < 16 or w < 16:
        return arr, False

    F_gray = np.fft.fftshift(np.fft.fft2(gray - np.mean(gray)))
    log_mag = np.log1p(np.abs(F_gray)).astype(np.float32)
    bg = _box_mean_2d(log_mag, radius=5)
    diff = log_mag - bg

    yy, xx = np.ogrid[:h, :w]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    # Protect DC neighborhood and horizontal/vertical wraparound axes
    valid = (r2 > 36) & (np.abs(yy - cy) > 2) & (np.abs(xx - cx) > 2)
    if not np.any(valid):
        return arr, False

    valid_vals = diff[valid]
    med = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - med))) / 0.67448975 + 1e-6
    z_score = (diff - med) / mad

    spikes = valid & (z_score > z_thresh) & (diff > 1.8)
    if not np.any(spikes):
        return arr, False

    spike_coords = np.argwhere(spikes)
    if len(spike_coords) > 12:
        strengths = z_score[spikes]
        top_idx = np.argsort(strengths)[-12:]
        spike_coords = spike_coords[top_idx]

    mask = np.ones((h, w), dtype=np.float32)
    sigma_notch = 2.2
    inv_2s2 = np.float32(1.0 / (2.0 * sigma_notch * sigma_notch))
    for sy, sx in spike_coords:
        d2 = (yy - sy) ** 2 + (xx - sx) ** 2
        mask *= (np.float32(1.0) - np.exp(-d2 * inv_2s2))

    if is_3d:
        out = np.empty_like(arr)
        for c in range(arr.shape[2]):
            ch = arr[..., c]
            mean_c = np.mean(ch)
            Fc = np.fft.fftshift(np.fft.fft2(ch - mean_c))
            out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(Fc * mask))).astype(np.float32) + mean_c
    else:
        mean_c = np.mean(arr)
        Fc = np.fft.fftshift(np.fft.fft2(arr - mean_c))
        out = np.real(np.fft.ifft2(np.fft.ifftshift(Fc * mask))).astype(np.float32) + mean_c

    return np.clip(out, 0.0, 1.0), True


# ---------------------------------------------------------------------------
# 5. Homomorphic Log-Domain Auto-ROF (Multiplicative Speckle Noise)
# ---------------------------------------------------------------------------

def homomorphic_rof_denoise(
    noisy_img: np.ndarray,
    eps: float = 0.08,
) -> Tuple[np.ndarray, AdaptiveResult]:
    """
    Homomorphic log-domain ROF denoising for multiplicative speckle noise:
        y = log(f + eps) -> Auto-ROF(y) -> u = exp(z) - eps (mean-corrected).
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = np.clip(orig.astype(np.float32, copy=False), 0.0, 1.0)

    eps_t = np.float32(eps)
    log_img = np.log(arr + eps_t)
    est_log = estimate_noise_std_calibrated(log_img) * 0.96
    log_den, hist = rof_denoise_autotune(log_img, target_std=est_log, fast_float32=True)

    restored = np.exp(log_den) - eps_t
    # Mean-preserving bias correction for Jensen's inequality in exp()
    if arr.ndim == 3:
        for c in range(arr.shape[2]):
            scale = float(np.mean(arr[..., c] + eps_t) / (np.mean(restored[..., c] + eps_t) + 1e-8))
            restored[..., c] = (restored[..., c] + eps_t) * np.float32(scale) - eps_t
    else:
        scale = float(np.mean(arr + eps_t) / (np.mean(restored + eps_t) + 1e-8))
        restored = (restored + eps_t) * np.float32(scale) - eps_t

    restored = np.clip(restored, 0.0, 1.0)
    return restored.astype(orig_dtype, copy=False), AdaptiveResult(
        regime="homomorphic_speckle",
        regime_label=REGIME_LABELS["homomorphic_speckle"],
        estimated_std=hist.target_std,
        effective_weight=hist.weights[-1] if hist.weights else 0.0,
        steps=len(hist.weights),
        converged=hist.converged,
        weight_history=list(hist.weights),
        residual_history=list(hist.residual_stds),
    )


# ---------------------------------------------------------------------------
# 6. Generalized Anscombe VST + Auto-ROF (Poisson Shot Noise)
# ---------------------------------------------------------------------------

def poisson_anscombe_rof_denoise(noisy_img: np.ndarray) -> Tuple[np.ndarray, AdaptiveResult]:
    """
    Variance-stabilized Poisson denoising using blind photon-gain estimation,
    forward Anscombe transform A(y) = 2*sqrt(y + 3/8), Auto-ROF in stabilized
    space, and Makitalo-Foi closed-form unbiased inverse transform.
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = np.clip(orig.astype(np.float32, copy=False), 0.0, 1.0)

    # Blindly estimate photon gain alpha (var ~= alpha * mean)
    ch = arr[..., 0] if arr.ndim == 3 else arr
    lap = _immerkaer_laplacian(ch)
    bh, bw = lap.shape[0] // 16, lap.shape[1] // 16
    if bh >= 2 and bw >= 2:
        l_blk = lap[:bh * 16, :bw * 16].reshape(bh, 16, bw, 16)
        m_blk = ch[1:1 + bh * 16, 1:1 + bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3)).ravel()
        v_blk = (np.median(np.abs(l_blk), axis=(1, 3)) / 0.67448975).ravel() ** 2
        valid = (m_blk > 0.08) & (m_blk < 0.92)
        if np.sum(valid) > 4:
            alpha = float(np.median(v_blk[valid] / (m_blk[valid] + 1e-6)))
        else:
            alpha = float(estimate_noise_std(arr) ** 2 / max(float(np.mean(arr)), 0.1))
    else:
        alpha = float(estimate_noise_std(arr) ** 2 / max(float(np.mean(arr)), 0.1))

    alpha = float(np.clip(alpha, 1e-4, 0.25))
    y = arr / np.float32(alpha)

    # Forward Anscombe transform
    z = np.float32(2.0) * np.sqrt(np.maximum(y + np.float32(0.375), np.float32(0.0)))
    est_z = estimate_noise_std_calibrated(z) * 0.96
    z_den, hist = rof_denoise_autotune(z, target_std=est_z, fast_float32=True)

    # Makitalo-Foi closed-form unbiased inverse Anscombe
    z_min = np.float32(1.2247449)  # sqrt(3/2)
    z_safe = np.maximum(z_den, z_min)
    sqrt_15 = np.float32(1.2247449)
    inv_y = (
        np.float32(0.25) * (z_safe ** 2)
        + np.float32(0.25) * sqrt_15 / z_safe
        - np.float32(1.375) / (z_safe ** 2)
        + np.float32(0.625) * sqrt_15 / (z_safe ** 3)
        - np.float32(0.125)
    )
    inv_y = np.where(z_den < z_min, np.float32(0.0), inv_y)
    restored = np.clip(inv_y * np.float32(alpha), 0.0, 1.0)

    return restored.astype(orig_dtype, copy=False), AdaptiveResult(
        regime="anscombe_poisson",
        regime_label=REGIME_LABELS["anscombe_poisson"],
        estimated_std=hist.target_std,
        effective_weight=hist.weights[-1] if hist.weights else 0.0,
        steps=len(hist.weights),
        converged=hist.converged,
        weight_history=list(hist.weights),
        residual_history=list(hist.residual_stds),
    )


# ---------------------------------------------------------------------------
# 7. Second-Order Total Generalized Variation (TGV^2) Primal-Dual Solver
# ---------------------------------------------------------------------------

def tgv2_denoise(
    noisy_img: np.ndarray,
    alpha1: float = 0.12,
    alpha0: float | None = None,
    n_iter: int = 120,
) -> np.ndarray:
    """
    Second-order Total Generalized Variation (Bredies-Kunisch-Pock TGV^2)
    solved via Chambolle-Pock primal-dual hybrid gradient:
        min_{u, w} 0.5 ||u - f||_2^2 + alpha1 ||grad(u) - w||_1 + alpha0 ||E(w)||_1
    Eliminates piecewise-constant staircasing on smooth ramps and gradients.
    """
    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = orig.astype(np.float32, copy=False)

    if arr.ndim == 3:
        out = np.empty(arr.shape, dtype=orig_dtype)
        for c in range(arr.shape[2]):
            out[..., c] = tgv2_denoise(arr[..., c], alpha1=alpha1, alpha0=alpha0, n_iter=n_iter)
        return out

    if alpha1 <= 0:
        return orig.astype(orig_dtype, copy=True)

    a1 = np.float32(alpha1)
    a0 = np.float32(2.0 * alpha1 if alpha0 is None else alpha0)

    f = arr
    u = f.copy()
    u_bar = f.copy()
    wx = np.zeros_like(f)
    wy = np.zeros_like(f)
    wx_bar = np.zeros_like(f)
    wy_bar = np.zeros_like(f)

    # Dual variables: p = (px, py) for grad(u)-w, q = (qxx, qyy, qxy) for sym-grad E(w)
    px = np.zeros_like(f)
    py = np.zeros_like(f)
    qxx = np.zeros_like(f)
    qyy = np.zeros_like(f)
    qxy = np.zeros_like(f)

    gx = np.empty_like(f)
    gy = np.empty_like(f)
    div_p = np.empty_like(f)
    div_qx = np.empty_like(f)
    div_qy = np.empty_like(f)
    exx = np.empty_like(f)
    eyy = np.empty_like(f)
    exy_x = np.empty_like(f)
    exy_y = np.empty_like(f)

    # Operator norm bound L^2 <= 12 -> tau = sigma = 1 / sqrt(12) ~= 0.28
    tau = np.float32(0.25)
    sigma = np.float32(0.25)
    inv_1_plus_tau = np.float32(1.0 / (1.0 + 0.25))
    one_t = np.float32(1.0)
    half_t = np.float32(0.5)

    for _ in range(n_iter):
        # 1. Dual update p: proj_{|p| <= a1}(p + sigma * (grad(u_bar) - w_bar))
        _compute_gradient_inplace(u_bar, gx, gy)
        px += sigma * (gx - wx_bar)
        py += sigma * (gy - wy_bar)
        norm_p = np.maximum(np.sqrt(px * px + py * py) / a1, one_t)
        px /= norm_p
        py /= norm_p

        # 2. Dual update q: proj_{|q|_F <= a0}(q + sigma * E(w_bar))
        # Backward-diff or forward-diff symmetric gradient E(w)
        _compute_gradient_inplace(wx_bar, exx, exy_y)
        _compute_gradient_inplace(wy_bar, exy_x, eyy)
        exy = half_t * (exy_x + exy_y)

        qxx += sigma * exx
        qyy += sigma * eyy
        qxy += sigma * exy
        norm_q = np.maximum(np.sqrt(qxx * qxx + qyy * qyy + np.float32(2.0) * qxy * qxy) / a0, one_t)
        qxx /= norm_q
        qyy /= norm_q
        qxy /= norm_q

        # 3. Primal update u: prox_{tau/2 ||u - f||^2}(u + tau * div(p))
        _compute_divergence_inplace(px, py, div_p)
        u_prev = u.copy()
        u = (u + tau * (div_p + f)) * inv_1_plus_tau

        # 4. Primal update w: w + tau * (p + div_sym(q))
        _compute_divergence_inplace(qxx, qxy, div_qx)
        _compute_divergence_inplace(qxy, qyy, div_qy)
        wx_prev = wx.copy()
        wy_prev = wy.copy()
        wx = wx + tau * (px + div_qx)
        wy = wy + tau * (py + div_qy)

        # 5. Extrapolation
        u_bar = u + (u - u_prev)
        wx_bar = wx + (wx - wx_prev)
        wy_bar = wy + (wy - wy_prev)

    return u.astype(orig_dtype, copy=False)


# ---------------------------------------------------------------------------
# 8. Blind Statistical Regime Detector & Adaptive Auto-Dispatcher
# ---------------------------------------------------------------------------

def detect_noise_regime(noisy_img: np.ndarray) -> str:
    """
    Blindly classify the dominant noise regime from statistical signatures:
      - 'impulse_tv_l1':         Saturated outliers deviating sharply from 3x3 median
      - 'spectral_notch_rof':    Sharp off-DC sinusoidal peaks in 2D FFT spectrum
      - 'homomorphic_speckle':   Heteroscedastic std ~ mean^p with p > 0.72
      - 'anscombe_poisson':      Heteroscedastic std ~ mean^p with 0.25 < p <= 0.72
      - 'bregman_calibrated_rof': Additive homoscedastic noise (Gaussian/Uniform/Laplace/Rayleigh)
    """
    arr = np.asarray(noisy_img, dtype=np.float32)
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr

    # 1. Impulse noise signature
    med = _median_3x3(gray)
    imp_frac = float(np.mean((np.abs(gray - med) > 0.25) & ((gray <= 0.015) | (gray >= 0.985))))
    if imp_frac > 0.004:
        return "impulse_tv_l1"

    # 2. Periodic sinusoidal interference signature
    _, has_periodic = spectral_notch_prefilter(arr)
    if has_periodic:
        return "spectral_notch_rof"

    # 3. Heteroscedasticity power-law signature (Speckle vs Poisson vs Additive)
    ch = arr[..., 0] if arr.ndim == 3 else arr
    lap = _immerkaer_laplacian(ch)
    bh, bw = lap.shape[0] // 16, lap.shape[1] // 16
    if bh >= 3 and bw >= 3:
        l_blk = lap[:bh * 16, :bw * 16].reshape(bh, 16, bw, 16)
        m_blk = ch[1:1 + bh * 16, 1:1 + bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3)).ravel()
        s_blk = (np.median(np.abs(l_blk), axis=(1, 3)) / 0.67448975).ravel()
        # Exclude clipped dark/bright boundaries so clipped AWGN isn't misclassified
        interior = (m_blk > 0.18) & (m_blk < 0.82) & (s_blk > 1e-4)
        if np.sum(interior) >= 8 and np.std(m_blk[interior]) > 0.05:
            m_i = m_blk[interior]
            s_i = s_blk[interior]
            corr = float(np.corrcoef(m_i, s_i)[0, 1])
            if corr > 0.72:
                power = float(np.polyfit(np.log(m_i), np.log(s_i), 1)[0])
                if power > 0.72:
                    return "homomorphic_speckle"
                if power > 0.25:
                    return "anscombe_poisson"

    return "bregman_calibrated_rof"


def adaptive_rof_denoise(
    noisy_img: np.ndarray,
    regime: str | None = None,
) -> Tuple[np.ndarray, AdaptiveResult]:
    """
    Blindly detect the noise regime (unless explicitly forced via `regime`)
    and apply the mathematically optimal extension over classical ROF.
    """
    chosen = detect_noise_regime(noisy_img) if regime is None else regime

    if chosen == "impulse_tv_l1":
        return impulse_tv_l1_denoise(noisy_img)

    if chosen == "spectral_notch_rof":
        notched, _ = spectral_notch_prefilter(noisy_img)
        out, info = bregman_rof_denoise(notched)
        info.regime = "spectral_notch_rof"
        info.regime_label = REGIME_LABELS["spectral_notch_rof"]
        return out, info

    if chosen == "homomorphic_speckle":
        return homomorphic_rof_denoise(noisy_img)

    if chosen == "anscombe_poisson":
        return poisson_anscombe_rof_denoise(noisy_img)

    if chosen == "tgv2":
        est = estimate_noise_std_calibrated(noisy_img)
        a1 = float(max(0.85 * est, 1e-4))
        out = np.clip(tgv2_denoise(noisy_img, alpha1=a1, n_iter=100), 0.0, 1.0)
        res = float(np.sqrt(np.mean((np.asarray(noisy_img, dtype=np.float32) - out) ** 2)))
        return out, AdaptiveResult(
            regime="tgv2",
            regime_label=REGIME_LABELS["tgv2"],
            estimated_std=est,
            effective_weight=a1,
            steps=1,
            converged=True,
            weight_history=[a1],
            residual_history=[res],
        )

    if chosen == "bregman_calibrated_rof":
        return bregman_rof_denoise(noisy_img)

    raise ValueError(f"Unknown regime: {chosen}")
