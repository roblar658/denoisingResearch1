"""
Parallel execution engine for applying 8 distinct noise models and running
both Classical Auto-ROF and Improved Adaptive ROF concurrently across all 8 variants.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import time
from typing import List, Optional, Tuple
import numpy as np

from noise_models import NOISE_MODELS, NOISE_REGISTRY
from rof_denoise import psnr, rof_denoise_autotune
from rof_improved import adaptive_rof_denoise


@dataclass
class NoiseRunResult:
    """Result container for a single noise-type denoising benchmark."""
    name: str
    noisy: np.ndarray
    classic_denoised: np.ndarray
    improved_denoised: np.ndarray
    noisy_psnr: float
    classic_psnr: float
    improved_psnr: float
    regime: str
    regime_label: str
    estimated_std: float
    classic_weight: float
    improved_weight: float
    classic_ms: float
    improved_ms: float
    weight_history: List[float] = field(default_factory=list)
    residual_history: List[float] = field(default_factory=list)
    classic_residual_history: List[float] = field(default_factory=list)

    @property
    def denoised(self) -> np.ndarray:
        return self.improved_denoised

    @property
    def denoised_psnr(self) -> float:
        return self.improved_psnr

    @property
    def elapsed_ms(self) -> float:
        return self.improved_ms


def load_image(path: str, max_dim: Optional[int] = 1024) -> np.ndarray:
    """Load an image from disk as float32 in [0, 1]."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGB")
            elif im.mode not in ("L", "RGB"):
                im = im.convert("RGB")

            if max_dim is not None and max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            arr = np.asarray(im, dtype=np.float32) / np.float32(255.0)
    except ImportError:
        import matplotlib.image as mpimg

        arr = np.asarray(mpimg.imread(path), dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / np.float32(255.0)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]

    return np.clip(arr, 0.0, 1.0)


def _process_single_noise_task(args: Tuple[str, np.ndarray, float, int, bool]) -> NoiseRunResult:
    """
    Picklable top-level worker function for ProcessPoolExecutor.
    Generates the specified noise variant and runs Improved Adaptive ROF
    (plus Classical Auto-ROF when `compare_classic=True`).
    """
    name, clean, strength, seed, compare_classic = args
    noise_fn = NOISE_REGISTRY[name]
    noisy = noise_fn(clean, strength, seed)
    p_noisy = psnr(clean, noisy)

    # Improved Adaptive ROF
    t0 = time.perf_counter()
    imp_u, imp_info = adaptive_rof_denoise(noisy)
    imp_u = np.clip(imp_u, 0.0, 1.0)
    imp_ms = (time.perf_counter() - t0) * 1000.0
    p_imp = psnr(clean, imp_u)

    if compare_classic:
        tc0 = time.perf_counter()
        cls_u, cls_hist = rof_denoise_autotune(noisy, fast_float32=True)
        cls_u = np.clip(cls_u, 0.0, 1.0)
        cls_ms = (time.perf_counter() - tc0) * 1000.0
        p_cls = psnr(clean, cls_u)
        cls_w = cls_hist.weights[-1] if cls_hist.weights else 0.0
        cls_res_hist = list(cls_hist.residual_stds)
    else:
        cls_u = imp_u
        cls_ms = 0.0
        p_cls = p_imp
        cls_w = imp_info.effective_weight
        cls_res_hist = []

    return NoiseRunResult(
        name=name,
        noisy=noisy,
        classic_denoised=cls_u,
        improved_denoised=imp_u,
        noisy_psnr=p_noisy,
        classic_psnr=p_cls,
        improved_psnr=p_imp,
        regime=imp_info.regime,
        regime_label=imp_info.regime_label,
        estimated_std=imp_info.estimated_std,
        classic_weight=cls_w,
        improved_weight=imp_info.effective_weight,
        classic_ms=cls_ms,
        improved_ms=imp_ms,
        weight_history=list(imp_info.weight_history),
        residual_history=list(imp_info.residual_history),
        classic_residual_history=cls_res_hist,
    )


def run_all_8_parallel(
    clean_img: np.ndarray,
    strength: float = 0.12,
    base_seed: int = 42,
    use_processes: bool = True,
    compare_classic: bool = True,
    max_workers: Optional[int] = None,
) -> Tuple[List[NoiseRunResult], float]:
    """
    Apply all 8 noise types and run Improved Adaptive ROF (and optionally
    Classical Auto-ROF for side-by-side comparison) in parallel.
    """
    clean = np.clip(np.asarray(clean_img, dtype=np.float32), 0.0, 1.0)
    tasks = [
        (name, clean, float(strength), base_seed + idx, bool(compare_classic))
        for idx, (name, _) in enumerate(NOISE_MODELS)
    ]
    workers = max_workers or min(8, os.cpu_count() or 4)

    t0 = time.perf_counter()
    if use_processes:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_process_single_noise_task, tasks))
        except (PermissionError, OSError):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_process_single_noise_task, tasks))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_single_noise_task, tasks))

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    return results, total_wall_ms
