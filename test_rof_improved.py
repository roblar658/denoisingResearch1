"""
Comprehensive test suite for optimized ROF denoising with auto-tuning feedback.
Compatible with both `unittest` (standard library) and `pytest`.
"""

import time
import unittest
import numpy as np

from rof_denoise import (
    AutoTuneHistory,
    _compute_divergence_inplace,
    _compute_gradient_inplace,
    estimate_noise_std,
    generate_test_image,
    psnr,
    rof_denoise,
    rof_denoise_autotune,
)


def _reference_chambolle(noisy: np.ndarray, weight: float, n_iter: int = 800, tau: float = 0.125) -> np.ndarray:
    """Unoptimized textbook Chambolle dual projection used as mathematical ground truth."""
    px = np.zeros_like(noisy)
    py = np.zeros_like(noisy)
    div_p = np.zeros_like(noisy)
    gx = np.zeros_like(noisy)
    gy = np.zeros_like(noisy)

    for _ in range(n_iter):
        _compute_divergence_inplace(px, py, div_p)
        u_dual = div_p - noisy / weight
        _compute_gradient_inplace(u_dual, gx, gy)
        norm = np.sqrt(gx**2 + gy**2)
        denom = 1.0 + tau * norm
        px = (px + tau * gx) / denom
        py = (py + tau * gy) / denom

    _compute_divergence_inplace(px, py, div_p)
    return noisy - weight * div_p


class TestOperators(unittest.TestCase):
    """Verify discrete calculus properties (adjointness of grad and -div)."""

    def test_grad_div_adjointness(self):
        """<grad(u), p> must equal <u, -div(p)> up to floating-point precision."""
        rng = np.random.default_rng(0)
        for shape in [(32, 32), (37, 53), (15, 29)]:
            u = rng.normal(size=shape)
            px = rng.normal(size=shape)
            py = rng.normal(size=shape)
            # Zero out boundary dual components not used by forward-diff gradient
            px[:, -1] = 0.0
            py[-1, :] = 0.0

            gx = np.empty_like(u)
            gy = np.empty_like(u)
            div_p = np.empty_like(u)

            _compute_gradient_inplace(u, gx, gy)
            _compute_divergence_inplace(px, py, div_p)

            lhs = float(np.sum(gx * px + gy * py))
            rhs = float(np.sum(u * (-div_p)))
            self.assertAlmostEqual(lhs, rhs, places=10)


class TestNoiseEstimation(unittest.TestCase):
    """Verify blind noise estimation across noise levels and image types."""

    def test_noise_estimation_accuracy_on_synthetic_image(self):
        rng = np.random.default_rng(123)
        clean = generate_test_image(256)
        for true_sigma in [0.02, 0.08, 0.15, 0.25]:
            noisy = clean + rng.normal(0.0, true_sigma, clean.shape)
            est = estimate_noise_std(noisy)
            rel_err = abs(est - true_sigma) / true_sigma
            self.assertLess(rel_err, 0.08, f"sigma={true_sigma}, est={est:.4f}")

    def test_noise_estimation_zero_on_constant_image(self):
        const = np.full((64, 64), 0.5)
        self.assertAlmostEqual(estimate_noise_std(const), 0.0, places=12)

    def test_noise_estimation_rgb(self):
        rng = np.random.default_rng(7)
        clean = generate_test_image(128, channels=3)
        true_sigma = 0.10
        noisy = clean + rng.normal(0.0, true_sigma, clean.shape)
        est = estimate_noise_std(noisy)
        self.assertLess(abs(est - true_sigma) / true_sigma, 0.08)

    def test_noise_estimation_invalid_shape(self):
        with self.assertRaises(ValueError):
            estimate_noise_std(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            estimate_noise_std(np.zeros((10,)))


class TestROFDenoise(unittest.TestCase):
    """Verify FISTA ROF solver correctness, conservation, and edge preservation."""

    def test_matches_reference_chambolle(self):
        """FISTA-accelerated solver must converge to the same fixed point as standard Chambolle."""
        rng = np.random.default_rng(42)
        clean = generate_test_image(96)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)

        ref = _reference_chambolle(noisy, weight=0.15, n_iter=2000)
        opt = rof_denoise(noisy, weight=0.15, n_iter=300, tol=0.0)

        rmse = float(np.sqrt(np.mean((ref - opt) ** 2)))
        self.assertLess(rmse, 1e-3, f"RMSE vs reference: {rmse}")

    def test_mean_preservation(self):
        """ROF with Neumann boundaries strictly preserves the mean image intensity."""
        rng = np.random.default_rng(99)
        noisy = generate_test_image(128) + rng.normal(0.0, 0.1, (128, 128))
        denoised = rof_denoise(noisy, weight=0.2, n_iter=80)
        self.assertAlmostEqual(float(np.mean(noisy)), float(np.mean(denoised)), places=10)

    def test_zero_weight_returns_copy(self):
        img = generate_test_image(64)
        out = rof_denoise(img, weight=0.0)
        np.testing.assert_array_equal(img, out)
        self.assertIsNot(img, out)

    def test_non_square_and_float32_support(self):
        rng = np.random.default_rng(5)
        img = rng.random((73, 119), dtype=np.float32)
        out = rof_denoise(img, weight=0.1, n_iter=40)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.float32)

    def test_rgb_denoising(self):
        rng = np.random.default_rng(11)
        clean = generate_test_image(128, channels=3)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)
        denoised = rof_denoise(noisy, weight=0.15, n_iter=80)
        self.assertEqual(denoised.shape, clean.shape)
        self.assertGreater(psnr(clean, denoised), psnr(clean, noisy) + 8.0)

    def test_edge_preservation_vs_noise_reduction(self):
        """Sharp step edge should remain steep while flat plateaus become smooth."""
        rng = np.random.default_rng(21)
        clean = np.zeros((100, 100), dtype=np.float64)
        clean[:, 50:] = 1.0
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)

        denoised = rof_denoise(noisy, weight=0.20, n_iter=120)

        # Flat region std should drop drastically
        left_std = float(np.std(denoised[:, :40]))
        self.assertLess(left_std, 0.025)

        # Step jump across boundary (col 49 -> col 50) should remain large
        edge_jump = float(np.mean(denoised[:, 50] - denoised[:, 49]))
        self.assertGreater(edge_jump, 0.80)

    def test_invalid_parameters(self):
        img = np.zeros((16, 16))
        with self.assertRaises(ValueError):
            rof_denoise(img, weight=-0.1)
        with self.assertRaises(ValueError):
            rof_denoise(img, tau=0.2)
        with self.assertRaises(ValueError):
            rof_denoise(img, n_iter=-5)


class TestAutoTuneFeedback(unittest.TestCase):
    """Verify closed-loop Morozov discrepancy auto-tuning behavior."""

    def test_autotune_converges_across_noise_levels(self):
        rng = np.random.default_rng(42)
        clean = generate_test_image(256)

        for sigma in [0.05, 0.12, 0.20]:
            noisy = clean + rng.normal(0.0, sigma, clean.shape)
            denoised, hist = rof_denoise_autotune(noisy, init_weight=0.01)

            self.assertIsInstance(hist, AutoTuneHistory)
            self.assertTrue(hist.converged, f"Did not converge for sigma={sigma}")

            # Residual std should track target_std closely
            final_res = hist.residual_stds[-1]
            self.assertLess(abs(final_res - hist.target_std) / hist.target_std, 0.02)

            # Significant PSNR improvement
            noisy_psnr = psnr(clean, noisy)
            denoised_psnr = psnr(clean, denoised)
            self.assertGreater(denoised_psnr, noisy_psnr + 9.0)

    def test_autotune_weight_scales_monotonically_with_noise(self):
        """Higher noise levels must produce higher auto-tuned regularization weights."""
        rng = np.random.default_rng(77)
        clean = generate_test_image(128)
        weights = []
        for sigma in [0.04, 0.10, 0.20]:
            noisy = clean + rng.normal(0.0, sigma, clean.shape)
            _, hist = rof_denoise_autotune(noisy)
            weights.append(hist.weights[-1])
        self.assertLess(weights[0], weights[1])
        self.assertLess(weights[1], weights[2])

    def test_autotune_noiseless_image(self):
        clean = generate_test_image(128)
        denoised, hist = rof_denoise_autotune(clean)
        self.assertTrue(hist.converged)
        self.assertEqual(hist.weights[-1], 0.0)
        np.testing.assert_array_equal(clean, denoised)

    def test_autotune_rgb(self):
        rng = np.random.default_rng(33)
        clean = generate_test_image(128, channels=3)
        noisy = clean + rng.normal(0.0, 0.12, clean.shape)
        denoised, hist = rof_denoise_autotune(noisy)
        self.assertEqual(denoised.shape, clean.shape)
        self.assertTrue(hist.converged)
        self.assertGreater(psnr(clean, denoised), psnr(clean, noisy) + 8.0)

    def test_fista_faster_convergence_than_standard_chambolle(self):
        """FISTA should reach closer to the optimum in 50 iterations than standard Chambolle."""
        rng = np.random.default_rng(101)
        clean = generate_test_image(128)
        noisy = clean + rng.normal(0.0, 0.15, clean.shape)

        ground_truth = _reference_chambolle(noisy, weight=0.20, n_iter=1500)
        std_50 = _reference_chambolle(noisy, weight=0.20, n_iter=50)
        fista_50 = rof_denoise(noisy, weight=0.20, n_iter=50, tol=0.0)

        err_std = float(np.mean((std_50 - ground_truth) ** 2))
        err_fista = float(np.mean((fista_50 - ground_truth) ** 2))
        self.assertLess(err_fista, err_std * 0.25)

    def test_performance_smoke_256x256(self):
        """Auto-tuning a 256x256 image should complete quickly (< 2.5s on CPU)."""
        rng = np.random.default_rng(42)
        clean = generate_test_image(256)
        noisy = clean + rng.normal(0.0, 0.15, clean.shape)

        t0 = time.perf_counter()
        _, hist = rof_denoise_autotune(noisy)
        elapsed = time.perf_counter() - t0

        self.assertTrue(hist.converged)
        self.assertLess(elapsed, 2.5, f"Auto-tune took {elapsed:.3f}s")


class TestEightNoiseModelsAndParallel(unittest.TestCase):
    """Verify all 8 noise types, image loading, and parallel ROF execution."""

    def test_all_8_noise_models_distinct_and_bounded(self):
        from noise_models import NOISE_MODELS

        clean = generate_test_image(128)
        self.assertEqual(len(NOISE_MODELS), 8)

        outputs = []
        for idx, (name, fn) in enumerate(NOISE_MODELS):
            noisy = fn(clean, 0.12, 500 + idx)
            self.assertEqual(noisy.shape, clean.shape, name)
            self.assertGreaterEqual(float(noisy.min()), 0.0, name)
            self.assertLessEqual(float(noisy.max()), 1.0, name)
            # Must actually alter the image
            self.assertGreater(float(np.mean(np.abs(noisy - clean))), 0.01, name)
            outputs.append((name, noisy))

        # Verify all 8 noisy images are distinct from each other
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                diff = float(np.mean(np.abs(outputs[i][1] - outputs[j][1])))
                self.assertGreater(diff, 0.005, f"{outputs[i][0]} too similar to {outputs[j][0]}")

    def test_parallel_run_all_8_processes_and_threads(self):
        from parallel_runner import run_all_8_parallel

        clean = generate_test_image(128)
        res_proc, wall_proc = run_all_8_parallel(clean, strength=0.12, use_processes=True)
        res_thr, wall_thr = run_all_8_parallel(clean, strength=0.12, use_processes=False)

        self.assertEqual(len(res_proc), 8)
        self.assertEqual(len(res_thr), 8)
        self.assertGreater(wall_proc, 0.0)
        self.assertGreater(wall_thr, 0.0)

        for rp, rt in zip(res_proc, res_thr):
            self.assertEqual(rp.name, rt.name)
            # Deterministic seed -> identical outputs between process and thread pools
            np.testing.assert_allclose(rp.denoised, rt.denoised, atol=1e-4)
            # Denoising should improve PSNR on all 8 noise types
            self.assertGreater(rp.denoised_psnr, rp.noisy_psnr, f"No PSNR gain on {rp.name}")

    def test_load_image_roundtrip(self):
        import tempfile
        import os
        from PIL import Image
        from parallel_runner import load_image

        arr = (generate_test_image(96, channels=3) * 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, "sample.png")
            Image.fromarray(arr).save(fpath)
            loaded = load_image(fpath)
            self.assertEqual(loaded.shape, (96, 96, 3))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertGreaterEqual(float(loaded.min()), 0.0)
            self.assertLessEqual(float(loaded.max()), 1.0)


    def test_graph_results_rendering(self):
        import matplotlib
        matplotlib.use("Agg")
        from parallel_runner import run_all_8_parallel
        from app_gui import render_graphs_figure, render_results_figure

        clean = generate_test_image(96)
        results, wall_ms = run_all_8_parallel(clean, strength=0.12, use_processes=False)
        for r in results:
            self.assertGreater(len(r.weight_history), 0)
            self.assertEqual(len(r.weight_history), len(r.residual_history))

        fig_img = render_results_figure(clean, results, wall_ms, compare_classic=False)
        fig_graph = render_graphs_figure(results, wall_ms)
        self.assertEqual(len(fig_img.axes), 16)
        self.assertEqual(len(fig_graph.axes), 4)


class TestImprovedMathematicalExtensions(unittest.TestCase):
    """Verify every mathematical extension over classical ROF."""

    def test_blind_regime_detection_across_all_8_noise_types(self):
        from noise_models import NOISE_MODELS
        from rof_improved import detect_noise_regime

        clean = generate_test_image(256, channels=3).astype(np.float32)
        expected = {
            "1. Gaussian (AWGN)": "bregman_calibrated_rof",
            "2. Salt & Pepper": "impulse_tv_l1",
            "3. Poisson (Shot)": "anscombe_poisson",
            "4. Speckle (Mult.)": "homomorphic_speckle",
            "5. Uniform": "bregman_calibrated_rof",
            "6. Laplace": "bregman_calibrated_rof",
            "7. Rayleigh": "bregman_calibrated_rof",
            "8. Periodic + Sensor": "spectral_notch_rof",
        }
        for idx, (name, fn) in enumerate(NOISE_MODELS):
            noisy = fn(clean, 0.12, 42 + idx)
            detected = detect_noise_regime(noisy)
            self.assertEqual(detected, expected[name], f"Misclassified {name} as {detected}")

    def test_improved_beats_classic_on_all_key_weaknesses(self):
        from parallel_runner import run_all_8_parallel

        clean = generate_test_image(256, channels=3).astype(np.float32)
        results, _ = run_all_8_parallel(clean, strength=0.12, use_processes=False, compare_classic=True)
        by_name = {r.name: r for r in results}

        # Huge wins on classical ROF weaknesses
        self.assertGreater(by_name["2. Salt & Pepper"].improved_psnr, by_name["2. Salt & Pepper"].classic_psnr + 15.0)
        self.assertGreater(by_name["8. Periodic + Sensor"].improved_psnr, by_name["8. Periodic + Sensor"].classic_psnr + 10.0)
        self.assertGreater(by_name["5. Uniform"].improved_psnr, by_name["5. Uniform"].classic_psnr + 6.0)
        self.assertGreater(by_name["4. Speckle (Mult.)"].improved_psnr, by_name["4. Speckle (Mult.)"].classic_psnr + 2.5)
        self.assertGreater(by_name["1. Gaussian (AWGN)"].improved_psnr, by_name["1. Gaussian (AWGN)"].classic_psnr + 0.5)

        # Average improvement across all 8 noise types must be substantial (> +4 dB)
        avg_delta = float(np.mean([r.improved_psnr - r.classic_psnr for r in results]))
        self.assertGreater(avg_delta, 4.0, f"Average delta only {avg_delta:.2f} dB")

    def test_bregman_reduces_contrast_loss_on_bright_shape(self):
        from rof_improved import bregman_rof_denoise

        rng = np.random.default_rng(7)
        clean = generate_test_image(128)
        noisy = np.clip(clean + rng.normal(0.0, 0.12, clean.shape), 0.0, 1.0).astype(np.float32)

        classic, _ = rof_denoise_autotune(noisy, fast_float32=True)
        bregman, info = bregman_rof_denoise(noisy)

        self.assertTrue(info.converged)
        # Measure contrast retention on the bright circle (value 0.95)
        circle_mask = clean > 0.90
        cls_bias = abs(float(np.mean(classic[circle_mask]) - 0.95))
        breg_bias = abs(float(np.mean(bregman[circle_mask]) - 0.95))
        self.assertLess(breg_bias, cls_bias, "Bregman should reduce contrast bias vs classical ROF")

    def test_tv_l1_primal_dual_impulse_robustness(self):
        from noise_models import add_salt_and_pepper_noise
        from rof_improved import tv_l1_denoise

        clean = generate_test_image(128).astype(np.float32)
        noisy = add_salt_and_pepper_noise(clean, strength=0.15, seed=99)
        u_l1 = tv_l1_denoise(noisy, weight=0.6, n_iter=70)
        self.assertGreater(psnr(clean, u_l1), psnr(clean, noisy) + 12.0)

    def test_tgv2_reduces_staircasing_on_smooth_ramp(self):
        from rof_improved import tgv2_denoise

        rng = np.random.default_rng(12)
        # Smooth linear intensity ramp (piecewise-affine, NOT piecewise-constant)
        ramp = np.tile(np.linspace(0.1, 0.9, 128, dtype=np.float32), (128, 1))
        noisy = np.clip(ramp + rng.normal(0.0, 0.08, ramp.shape).astype(np.float32), 0.0, 1.0)

        u_rof = rof_denoise(noisy, weight=0.14, n_iter=120)
        u_tgv = tgv2_denoise(noisy, alpha1=0.14, alpha0=0.28, n_iter=140)

        self.assertGreater(psnr(ramp, u_tgv), psnr(ramp, u_rof), "TGV^2 should outperform ROF on smooth ramps")

    def test_spectral_notch_removes_sinusoid(self):
        from noise_models import add_periodic_noise
        from rof_improved import spectral_notch_prefilter

        clean = generate_test_image(128).astype(np.float32)
        noisy = add_periodic_noise(clean, strength=0.15, seed=55)
        notched, detected = spectral_notch_prefilter(noisy)
        self.assertTrue(detected)
        self.assertGreater(psnr(clean, notched), psnr(clean, noisy) + 4.0)

    def test_gui_renderers_both_modes(self):
        import matplotlib
        matplotlib.use("Agg")
        from parallel_runner import run_all_8_parallel
        from app_gui import render_graphs_figure, render_results_figure

        clean = generate_test_image(96)
        results, wall_ms = run_all_8_parallel(clean, strength=0.12, use_processes=False, compare_classic=True)
        fig_cmp = render_results_figure(clean, results, wall_ms, compare_classic=True)
        fig_fast = render_results_figure(clean, results, wall_ms, compare_classic=False)
        fig_g = render_graphs_figure(results, wall_ms, compare_classic=True)
        self.assertEqual(len(fig_cmp.axes), 24)
        self.assertEqual(len(fig_fast.axes), 16)
        self.assertEqual(len(fig_g.axes), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
