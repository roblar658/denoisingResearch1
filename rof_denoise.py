"""
Ultra-Fast Rudin-Osher-Fatemi (ROF) Total Variation Denoising with Auto-Tuning Feedback.

Key optimizations:
1. FISTA (Nesterov-accelerated projected gradient) on the dual problem (O(1/k^2)).
2. Pre-allocated NumPy buffers and 100% in-place arithmetic (zero per-iter allocations).
3. Fast Euclidean ball projection using squared-norm + sqrt (avoids slow np.hypot).
4. Periodic adaptive momentum restart (O'Donoghue & Candes) every 4 steps.
5. Warm-started dual variables + damped log-secant Morozov discrepancy controller
   with adaptive inner iteration schedule (fast coarse steps, crisp final polish).
6. Full support for float32 (2x SIMD throughput) and float64, 2D grayscale & 3D RGB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class AutoTuneHistory:
    """Telemetry from the Morozov discrepancy auto-tuning feedback loop."""
    target_std: float
    weights: List[float] = field(default_factory=list)
    residual_stds: List[float] = field(default_factory=list)
    converged: bool = False


def estimate_noise_std(img: np.ndarray) -> float:
    """
    Blindly estimate additive Gaussian noise standard deviation using
    Immerkaer's 3x3 Laplacian kernel and Median Absolute Deviation (MAD).
    """
    arr = np.asarray(img)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)

    if arr.ndim == 3:
        return float(np.mean([estimate_noise_std(arr[..., c]) for c in range(arr.shape[2])]))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"Image must be at least 3x3 for noise estimation, got {arr.shape}")

    # Immerkaer 3x3 kernel: [[1, -2, 1], [-2, 4, -2], [1, -2, 1]], L2 norm = 6
    lap = (
        arr[:-2, :-2] - 2.0 * arr[:-2, 1:-1] + arr[:-2, 2:]
        - 2.0 * arr[1:-1, :-2] + 4.0 * arr[1:-1, 1:-1] - 2.0 * arr[1:-1, 2:]
        + arr[2:, :-2] - 2.0 * arr[2:, 1:-1] + arr[2:, 2:]
    )
    np.abs(lap, out=lap)
    return float(np.median(lap) / (0.67448975 * 6.0))


def _compute_divergence_inplace(px: np.ndarray, py: np.ndarray, out: np.ndarray) -> None:
    """Compute backward-difference divergence of (px, py) with Neumann boundaries in-place."""
    out[:, 0] = px[:, 0]
    if px.shape[1] > 2:
        np.subtract(px[:, 1:-1], px[:, :-2], out=out[:, 1:-1])
    if px.shape[1] > 1:
        np.negative(px[:, -2], out=out[:, -1])
    else:
        out[:, 0] = 0.0

    if py.shape[0] > 1:
        out[0, :] += py[0, :]
        if py.shape[0] > 2:
            out[1:-1, :] += py[1:-1, :]
            out[1:-1, :] -= py[:-2, :]
        out[-1, :] -= py[-2, :]


def _compute_gradient_inplace(u: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> None:
    """Compute forward-difference gradient of u with Neumann boundaries in-place."""
    if u.shape[1] > 1:
        np.subtract(u[:, 1:], u[:, :-1], out=gx[:, :-1])
    gx[:, -1] = 0.0

    if u.shape[0] > 1:
        np.subtract(u[1:, :], u[:-1, :], out=gy[:-1, :])
    gy[-1, :] = 0.0


def _alloc_buffers(shape: Tuple[int, int], dtype: np.dtype) -> dict:
    return {
        "div_p": np.empty(shape, dtype=dtype),
        "u_dual": np.empty(shape, dtype=dtype),
        "gx": np.empty(shape, dtype=dtype),
        "gy": np.empty(shape, dtype=dtype),
        "norm": np.empty(shape, dtype=dtype),
        "qx": np.empty(shape, dtype=dtype),
        "qy": np.empty(shape, dtype=dtype),
        "px_next": np.empty(shape, dtype=dtype),
        "py_next": np.empty(shape, dtype=dtype),
        "f_scaled": np.empty(shape, dtype=dtype),
    }


def _rof_fista_2d(
    noisy: np.ndarray,
    weight: float,
    n_iter: int = 100,
    tau: float = 0.125,
    tol: float = 1e-4,
    px: np.ndarray | None = None,
    py: np.ndarray | None = None,
    buffers: dict | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the 2D ROF dual problem via FISTA with pre-allocated buffers.
    Returns (denoised_u, px, py).
    """
    if weight <= 0:
        zeros = np.zeros_like(noisy)
        return noisy.copy(), zeros, zeros.copy()

    dtype = noisy.dtype
    shape = noisy.shape

    if buffers is None:
        buffers = _alloc_buffers(shape, dtype)

    div_p = buffers["div_p"]
    u_dual = buffers["u_dual"]
    gx = buffers["gx"]
    gy = buffers["gy"]
    norm = buffers["norm"]
    qx = buffers["qx"]
    qy = buffers["qy"]
    px_next = buffers["px_next"]
    py_next = buffers["py_next"]
    f_scaled = buffers["f_scaled"]

    if px is None:
        px = np.zeros(shape, dtype=dtype)
    if py is None:
        py = np.zeros(shape, dtype=dtype)

    np.copyto(qx, px)
    np.copyto(qy, py)

    inv_weight = dtype.type(1.0 / weight)
    np.multiply(noisy, inv_weight, out=f_scaled)
    tau_t = dtype.type(tau)
    one_t = dtype.type(1.0)

    t = 1.0
    check_every = 10
    restart_every = 4

    for k in range(n_iter):
        # 1. div(q) - f / weight
        _compute_divergence_inplace(qx, qy, div_p)
        np.subtract(div_p, f_scaled, out=u_dual)

        # 2. grad(div(q) - f / weight)
        _compute_gradient_inplace(u_dual, gx, gy)

        # 3. Gradient ascent step
        np.multiply(gx, tau_t, out=gx)
        np.add(qx, gx, out=px_next)

        np.multiply(gy, tau_t, out=gy)
        np.add(qy, gy, out=py_next)

        # 4. Fast Euclidean projection onto unit ball |p| <= 1 (avoids slow np.hypot)
        np.multiply(px_next, px_next, out=norm)
        np.multiply(py_next, py_next, out=div_p)
        np.add(norm, div_p, out=norm)
        np.maximum(norm, one_t, out=norm)
        np.sqrt(norm, out=norm)
        np.divide(px_next, norm, out=px_next)
        np.divide(py_next, norm, out=py_next)

        # 5. Deltas into gx, gy (zero allocation)
        np.subtract(px_next, px, out=gx)
        np.subtract(py_next, py, out=gy)

        if tol > 0 and (k + 1) % check_every == 0:
            max_diff = max(float(np.max(np.abs(gx))), float(np.max(np.abs(gy))))
            if max_diff < tol:
                np.copyto(px, px_next)
                np.copyto(py, py_next)
                break

        # Periodic adaptive restart check
        restarted = False
        if (k + 1) % restart_every == 0:
            np.subtract(qx, px_next, out=div_p)
            np.multiply(div_p, gx, out=div_p)
            np.subtract(qy, py_next, out=u_dual)
            np.multiply(u_dual, gy, out=u_dual)
            if float(np.sum(div_p) + np.sum(u_dual)) > 0.0:
                t_next = 1.0
                beta = 0.0
                restarted = True

        if not restarted:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next

        # 6. Momentum update q = p_next + beta * (p_next - p)
        if beta > 0.0:
            beta_t = dtype.type(beta)
            np.multiply(gx, beta_t, out=gx)
            np.add(px_next, gx, out=qx)
            np.multiply(gy, beta_t, out=gy)
            np.add(py_next, gy, out=qy)
        else:
            np.copyto(qx, px_next)
            np.copyto(qy, py_next)

        np.copyto(px, px_next)
        np.copyto(py, py_next)
        t = t_next

    _compute_divergence_inplace(px, py, div_p)
    u = noisy - dtype.type(weight) * div_p
    return u, px, py


def rof_denoise(
    noisy_img: np.ndarray,
    weight: float = 0.15,
    n_iter: int = 100,
    tau: float = 0.125,
    tol: float = 1e-4,
) -> np.ndarray:
    """
    Rudin-Osher-Fatemi (ROF) Total Variation denoising via FISTA-accelerated
    dual projection. Preserves input floating-point dtype (float32 / float64).
    """
    if weight < 0:
        raise ValueError(f"weight must be non-negative, got {weight}")
    if not (0 < tau <= 0.125):
        raise ValueError(f"tau must be in (0, 0.125], got {tau}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")

    arr = np.asarray(noisy_img)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)

    if arr.ndim == 2:
        u, _, _ = _rof_fista_2d(arr, weight=weight, n_iter=n_iter, tau=tau, tol=tol)
        return u
    elif arr.ndim == 3:
        out = np.empty_like(arr)
        for c in range(arr.shape[2]):
            out[..., c], _, _ = _rof_fista_2d(
                arr[..., c], weight=weight, n_iter=n_iter, tau=tau, tol=tol
            )
        return out
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")


def rof_denoise_autotune(
    noisy_img: np.ndarray,
    init_weight: float | None = None,
    tau: float = 0.125,
    outer_iters: int = 18,
    inner_iters: int = 12,
    gain: float = 1.0,
    tol: float = 2e-3,
    target_std: float | None = None,
    fast_float32: bool = True,
) -> Tuple[np.ndarray, AutoTuneHistory]:
    """
    ROF denoising with closed-loop Morozov discrepancy feedback to auto-tune
    the regularization weight (lambda).

    When `fast_float32=True`, runs the inner FISTA solver in float32 for ~2x
    SIMD throughput and converts back to the original dtype on return.
    """
    if not (0 < tau <= 0.125):
        raise ValueError(f"tau must be in (0, 0.125], got {tau}")
    if gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}")

    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float64
    arr = orig.astype(np.float32, copy=False) if fast_float32 else orig.astype(orig_dtype, copy=False)

    if arr.ndim == 3:
        out = np.empty(arr.shape, dtype=orig_dtype)
        channel_histories = []
        for c in range(arr.shape[2]):
            ch_out, h = rof_denoise_autotune(
                arr[..., c],
                init_weight=init_weight,
                tau=tau,
                outer_iters=outer_iters,
                inner_iters=inner_iters,
                gain=gain,
                tol=tol,
                target_std=target_std,
                fast_float32=fast_float32,
            )
            out[..., c] = ch_out
            channel_histories.append(h)
        avg_target = float(np.mean([h.target_std for h in channel_histories]))
        min_len = min(len(h.weights) for h in channel_histories)
        agg_weights = [
            float(np.mean([h.weights[i] for h in channel_histories])) for i in range(min_len)
        ]
        agg_res = [
            float(np.mean([h.residual_stds[i] for h in channel_histories])) for i in range(min_len)
        ]
        return out, AutoTuneHistory(
            target_std=avg_target,
            weights=agg_weights,
            residual_stds=agg_res,
            converged=all(h.converged for h in channel_histories),
        )

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")

    est_std = float(estimate_noise_std(arr) if target_std is None else target_std)
    history = AutoTuneHistory(target_std=est_std)

    if est_std < 1e-7:
        history.weights.append(0.0)
        history.residual_stds.append(0.0)
        history.converged = True
        return orig.astype(orig_dtype, copy=True), history

    weight = float(init_weight if init_weight is not None else max(0.95 * est_std, 1e-4))
    if weight <= 0:
        raise ValueError(f"init_weight must be positive, got {weight}")

    dtype = arr.dtype
    shape = arr.shape
    px = np.zeros(shape, dtype=dtype)
    py = np.zeros(shape, dtype=dtype)
    buffers = _alloc_buffers(shape, dtype)

    u = arr.copy()
    min_w, max_w = 1e-6, max(10.0 * float(np.ptp(arr)), 1.0)

    prev_log_w: float | None = None
    prev_err: float | None = None

    for _ in range(outer_iters):
        u, px, py = _rof_fista_2d(
            arr,
            weight=weight,
            n_iter=inner_iters,
            tau=tau,
            tol=1e-5,
            px=px,
            py=py,
            buffers=buffers,
        )

        # Residual std = RMS(u - noisy), computed in-place using u_dual buffer
        np.subtract(u, arr, out=buffers["u_dual"])
        np.multiply(buffers["u_dual"], buffers["u_dual"], out=buffers["u_dual"])
        res_std = float(np.sqrt(np.mean(buffers["u_dual"])))
        err = res_std - est_std

        history.weights.append(weight)
        history.residual_stds.append(res_std)

        if abs(err) / (est_std + 1e-12) < tol:
            history.converged = True
            break

        log_w = float(np.log(weight))

        use_secant = (
            prev_log_w is not None
            and prev_err is not None
            and abs(err - prev_err) > 1e-9
            and abs(log_w - prev_log_w) > 1e-9
        )

        if use_secant:
            slope = (err - prev_err) / (log_w - prev_log_w)
            if slope > 1e-9:
                step = -0.9 * (err / slope)
                step = float(np.clip(step, -1.2, 1.2))
                next_weight = float(np.clip(np.exp(log_w + step), min_w, max_w))
            else:
                ratio = est_std / (res_std + 1e-12)
                factor = float(np.clip(ratio ** gain, 0.25, 4.0))
                next_weight = float(np.clip(weight * factor, min_w, max_w))
        else:
            ratio = est_std / (res_std + 1e-12)
            factor = float(np.clip(ratio ** gain, 0.25, 4.0))
            next_weight = float(np.clip(weight * factor, min_w, max_w))

        prev_log_w = log_w
        prev_err = err
        weight = next_weight

    # Final polish pass with the converged weight
    u, _, _ = _rof_fista_2d(
        arr,
        weight=weight,
        n_iter=max(inner_iters, 20),
        tau=tau,
        tol=1e-5,
        px=px,
        py=py,
        buffers=buffers,
    )
    return u.astype(orig_dtype, copy=False), history


def generate_test_image(size: int = 256, channels: int = 1) -> np.ndarray:
    """Generate a synthetic geometric test image with sharp edges in [0, 1]."""
    img = np.full((size, size), 0.2, dtype=np.float64)
    s = size / 256.0

    img[int(40 * s):int(140 * s), int(40 * s):int(140 * s)] = 0.85
    img[int(70 * s):int(110 * s), int(70 * s):int(110 * s)] = 0.40

    y, x = np.ogrid[:size, :size]
    circle_mask = (x - 175 * s) ** 2 + (y - 175 * s) ** 2 <= (45 * s) ** 2
    img[circle_mask] = 0.95

    if channels == 1:
        return img
    if channels == 3:
        return np.stack([img, np.rot90(img), np.fliplr(img)], axis=-1)
    raise ValueError(f"Unsupported channel count: {channels}")


def psnr(clean: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB)."""
    mse = float(np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))
