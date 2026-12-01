"""
Eight distinct image noise models for evaluating ROF Total Variation denoising.
All functions accept float images in [0, 1] (2D grayscale or 3D RGB) and return
a noisy float32 image clipped to [0, 1].
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np


def add_gaussian_noise(img: np.ndarray, strength: float = 0.12, seed: int = 101) -> np.ndarray:
    """1. Additive White Gaussian Noise (AWGN)."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, strength, img.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def add_salt_and_pepper_noise(img: np.ndarray, strength: float = 0.12, seed: int = 102) -> np.ndarray:
    """2. Salt & Pepper (impulse) noise setting random pixels to 0 or 1."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32).copy()
    amount = float(np.clip(strength * 0.8, 0.01, 0.45))
    mask = rng.random(img.shape[:2])
    salt = mask < (amount * 0.5)
    pepper = (mask >= (amount * 0.5)) & (mask < amount)
    noisy[salt] = 1.0
    noisy[pepper] = 0.0
    return noisy


def add_poisson_noise(img: np.ndarray, strength: float = 0.12, seed: int = 103) -> np.ndarray:
    """3. Poisson (shot / photon-counting) noise."""
    rng = np.random.default_rng(seed)
    arr = np.clip(img.astype(np.float32), 0.0, 1.0)
    # Scale intensity to photon counts: higher strength -> fewer photons -> more noise
    peak = max(1.0 / max(strength * strength * 4.0, 1e-4), 4.0)
    noisy = rng.poisson(arr * peak).astype(np.float32) / np.float32(peak)
    return np.clip(noisy, 0.0, 1.0)


def add_speckle_noise(img: np.ndarray, strength: float = 0.12, seed: int = 104) -> np.ndarray:
    """4. Multiplicative Speckle noise: I * (1 + N(0, sigma^2))."""
    rng = np.random.default_rng(seed)
    arr = img.astype(np.float32)
    sigma = strength * 1.8
    noise = rng.normal(0.0, sigma, arr.shape).astype(np.float32)
    return np.clip(arr + arr * noise, 0.0, 1.0)


def add_uniform_noise(img: np.ndarray, strength: float = 0.12, seed: int = 105) -> np.ndarray:
    """5. Additive Uniform noise in [-a, a] matched to std = strength."""
    rng = np.random.default_rng(seed)
    half_width = strength * np.sqrt(3.0)
    noise = rng.uniform(-half_width, half_width, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0.0, 1.0)


def add_laplace_noise(img: np.ndarray, strength: float = 0.12, seed: int = 106) -> np.ndarray:
    """6. Additive Laplace (heavy-tailed) noise matched to std = strength."""
    rng = np.random.default_rng(seed)
    scale = strength / np.sqrt(2.0)
    noise = rng.laplace(0.0, scale, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0.0, 1.0)


def add_rayleigh_noise(img: np.ndarray, strength: float = 0.12, seed: int = 107) -> np.ndarray:
    """7. Zero-mean shifted Rayleigh noise (common in radar/ultrasound)."""
    rng = np.random.default_rng(seed)
    # Std of Rayleigh(scale) is scale * sqrt((4 - pi) / 2) ~= 0.655136 * scale
    scale = strength / 0.655136
    raw = rng.rayleigh(scale, img.shape).astype(np.float32)
    mean_shift = np.float32(scale * np.sqrt(np.pi / 2.0))
    return np.clip(img.astype(np.float32) + (raw - mean_shift), 0.0, 1.0)


def add_periodic_noise(img: np.ndarray, strength: float = 0.12, seed: int = 108) -> np.ndarray:
    """8. Periodic sinusoidal interference combined with light sensor noise."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    y = np.linspace(0.0, 2.0 * np.pi * 12.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi * 8.0, w, dtype=np.float32)[None, :]
    wave = (np.float32(strength * 1.1) * np.sin(x + y)).astype(np.float32)
    if img.ndim == 3:
        wave = wave[..., None]
    sensor = rng.normal(0.0, strength * 0.45, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + wave + sensor, 0.0, 1.0)


NOISE_MODELS: List[Tuple[str, Callable[[np.ndarray, float, int], np.ndarray]]] = [
    ("1. Gaussian (AWGN)", add_gaussian_noise),
    ("2. Salt & Pepper", add_salt_and_pepper_noise),
    ("3. Poisson (Shot)", add_poisson_noise),
    ("4. Speckle (Mult.)", add_speckle_noise),
    ("5. Uniform", add_uniform_noise),
    ("6. Laplace", add_laplace_noise),
    ("7. Rayleigh", add_rayleigh_noise),
    ("8. Periodic + Sensor", add_periodic_noise),
]

NOISE_REGISTRY: Dict[str, Callable[[np.ndarray, float, int], np.ndarray]] = dict(NOISE_MODELS)
