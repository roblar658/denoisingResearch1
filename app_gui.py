"""
Interactive GUI for uploading an image, adding 8 distinct noise types,
running Improved Adaptive ROF (and optional Classical ROF comparison) in parallel,
and displaying both:
  - Tab 1: All 8 noise types side-by-side (Noisy | Klassisk ROF | Forbedret ROF)
  - Tab 2: 2x2 analytical graph dashboard (3-way PSNR, net improvement over
           classical ROF, convergence/regime telemetry, and parallel runtimes)

CLI usage:
    python app_gui.py                    # Opens GUI with "Last opp bilde" button
    python app_gui.py --image photo.png  # Loads photo.png directly and runs
    python app_gui.py --no-gui           # Headless run saving images + graphs PNGs
"""

from __future__ import annotations

import argparse
import os
import threading
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from parallel_runner import NoiseRunResult, load_image, run_all_8_parallel
from rof_denoise import generate_test_image


def _short_label(name: str) -> str:
    label = name.split(". ", 1)[-1]
    return label.split(" (", 1)[0]


def render_results_figure(
    clean: np.ndarray,
    results: List[NoiseRunResult],
    total_wall_ms: float,
    compare_classic: bool = True,
    fig: Optional[Figure] = None,
) -> Figure:
    """
    Draw all 8 noise types:
      - If compare_classic=True:  4x6 grid showing [Noisy | Klassisk ROF | Forbedret ROF] x 2 per row
      - If compare_classic=False: 4x4 grid showing [Noisy | Forbedret ROF] x 2 per row
    """
    if fig is None:
        fig = plt.figure(figsize=(19 if compare_classic else 16, 11), dpi=110)
    else:
        fig.clear()

    cmap = "gray" if clean.ndim == 2 else None
    cols = 6 if compare_classic else 4
    axes = fig.subplots(4, cols)

    for idx, res in enumerate(results):
        row = idx // 2
        step = 3 if compare_classic else 2
        c0 = (idx % 2) * step

        ax_noisy = axes[row, c0]
        ax_noisy.imshow(res.noisy, cmap=cmap, vmin=0.0, vmax=1.0)
        ax_noisy.set_title(
            f"{res.name}\nNoisy: {res.noisy_psnr:.1f} dB",
            fontsize=8.5,
            fontweight="bold",
        )
        ax_noisy.axis("off")

        if compare_classic:
            ax_cls = axes[row, c0 + 1]
            cls_gain = res.classic_psnr - res.noisy_psnr
            ax_cls.imshow(res.classic_denoised, cmap=cmap, vmin=0.0, vmax=1.0)
            ax_cls.set_title(
                f"Klassisk ROF: {res.classic_psnr:.1f} dB\n({cls_gain:+.1f} dB)",
                fontsize=8,
                color="#555555",
            )
            ax_cls.axis("off")
            ax_imp = axes[row, c0 + 2]
        else:
            ax_imp = axes[row, c0 + 1]

        imp_gain = res.improved_psnr - res.noisy_psnr
        delta_cls = res.improved_psnr - res.classic_psnr
        ax_imp.imshow(res.improved_denoised, cmap=cmap, vmin=0.0, vmax=1.0)
        if compare_classic:
            title_imp = (
                f"Forbedret: {res.improved_psnr:.1f} dB ({delta_cls:+.1f} vs kl.)\n"
                f"{res.regime_label} | {res.improved_ms:.0f} ms"
            )
        else:
            title_imp = (
                f"Forbedret: {res.improved_psnr:.1f} dB ({imp_gain:+.1f})\n"
                f"{res.regime_label} | {res.improved_ms:.0f} ms"
            )
        ax_imp.set_title(
            title_imp,
            fontsize=8,
            fontweight="bold",
            color="darkgreen" if imp_gain > 0 else "darkred",
        )
        ax_imp.axis("off")

    avg_imp_gain = float(np.mean([r.improved_psnr - r.noisy_psnr for r in results]))
    if compare_classic:
        avg_cls_gain = float(np.mean([r.classic_psnr - r.noisy_psnr for r in results]))
        title_str = (
            f"Forbedret Adaptiv ROF vs Klassisk ROF (8 støytyper parallelt) — "
            f"Snitt gevinst: {avg_cls_gain:+.2f} dB -> {avg_imp_gain:+.2f} dB "
            f"({avg_imp_gain - avg_cls_gain:+.2f} dB) | Total tid: {total_wall_ms:.0f} ms"
        )
    else:
        sum_ms = sum(r.improved_ms for r in results)
        speedup = sum_ms / max(total_wall_ms, 1e-6)
        title_str = (
            f"Forbedret Adaptiv ROF på 8 støytyper (parallelt) — "
            f"Snitt PSNR-gevinst: {avg_imp_gain:+.2f} dB | "
            f"Tid: {total_wall_ms:.0f} ms ({speedup:.1f}x parallell)"
        )

    fig.suptitle(title_str, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def render_graphs_figure(
    results: List[NoiseRunResult],
    total_wall_ms: float,
    compare_classic: bool = True,
    fig: Optional[Figure] = None,
) -> Figure:
    """
    Draw a 2x2 analytical graph dashboard summarizing all 8 parallel runs:
      1. PSNR Comparison (Noisy vs Klassisk ROF vs Forbedret ROF)
      2. Net Improvement over Classical ROF (+dB delta bar chart)
      3. Normalized Residual Convergence across steps
      4. Runtime per Noise Type (ms) vs Total Parallel Wall Time
    """
    if fig is None:
        fig = plt.figure(figsize=(16, 10), dpi=110)
    else:
        fig.clear()

    axes = fig.subplots(2, 2)
    labels = [_short_label(r.name) for r in results]
    x = np.arange(len(results))
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(results)))

    # --- Panel 1: 3-way PSNR Comparison ---
    ax1 = axes[0, 0]
    noisy_psnrs = [r.noisy_psnr for r in results]
    cls_psnrs = [r.classic_psnr for r in results]
    imp_psnrs = [r.improved_psnr for r in results]

    if compare_classic:
        w = 0.27
        ax1.bar(x - w, noisy_psnrs, w, label="Noisy", color="#95a5a6")
        ax1.bar(x, cls_psnrs, w, label="Klassisk Auto-ROF", color="#f39c12")
        bars_imp = ax1.bar(x + w, imp_psnrs, w, label="Forbedret Adaptiv ROF", color="#1e8449")
    else:
        w = 0.36
        ax1.bar(x - w / 2, noisy_psnrs, w, label="Noisy", color="#95a5a6")
        bars_imp = ax1.bar(x + w / 2, imp_psnrs, w, label="Forbedret Adaptiv ROF", color="#1e8449")

    for i, bar in enumerate(bars_imp):
        gain = imp_psnrs[i] - noisy_psnrs[i]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            imp_psnrs[i] + 0.6,
            f"{gain:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="darkgreen",
        )

    ax1.set_title("PSNR-sammenligning (Noisy vs Klassisk vs Forbedret ROF)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylim(0, max(imp_psnrs + cls_psnrs + noisy_psnrs) * 1.16 + 2.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    # --- Panel 2: Net Improvement over Classical ROF (or Total Gain) ---
    ax2 = axes[0, 1]
    if compare_classic:
        deltas = [r.improved_psnr - r.classic_psnr for r in results]
        bar_cols = ["#27ae60" if d >= 0 else "#c0392b" for d in deltas]
        bars_d = ax2.barh(x, deltas, color=bar_cols, alpha=0.9)
        ax2.axvline(0.0, color="black", linewidth=1.0)
        max_abs = max(abs(d) for d in deltas) if deltas else 1.0
        for bar, d, r in zip(bars_d, deltas, results):
            offset = max_abs * 0.025 if d >= 0 else -max_abs * 0.025
            ax2.text(
                d + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{d:+.2f} dB  [{r.regime_label}]",
                va="center",
                ha="left" if d >= 0 else "right",
                fontsize=8,
                fontweight="bold",
            )
        ax2.set_xlim(min(0.0, min(deltas) - max_abs * 0.35), max(deltas) * 1.55 + 1.0)
        ax2.set_title("Netto PSNR-forbedring over Klassisk Auto-ROF (+dB)", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Forbedring (dB)")
    else:
        gains = [r.improved_psnr - r.noisy_psnr for r in results]
        bars_d = ax2.barh(x, gains, color=colors, alpha=0.9)
        for bar, g, r in zip(bars_d, gains, results):
            ax2.text(
                g + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{g:+.1f} dB [{r.regime_label}]",
                va="center",
                fontsize=8,
            )
        ax2.set_xlim(0, max(gains) * 1.45 + 1.0)
        ax2.set_title("PSNR-gevinst og valgt matematisk metode", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("PSNR-gevinst (dB)")

    ax2.set_yticks(x)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    # --- Panel 3: Residual Convergence Trajectory ---
    ax3 = axes[1, 0]
    for idx, r in enumerate(results):
        if r.residual_history and r.estimated_std > 1e-8:
            steps = np.arange(1, len(r.residual_history) + 1)
            norm_res = [val / r.estimated_std for val in r.residual_history]
            ax3.plot(
                steps,
                norm_res,
                marker="o",
                markersize=4.5,
                linewidth=1.6,
                color=colors[idx],
                label=f"{labels[idx]} ({r.regime_label})",
            )
    ax3.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label=r"Mål ($\sigma_r = \hat{\sigma}$)")
    ax3.set_title(r"Konvergens per steg ($\sigma_r / \hat{\sigma}$)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Steg / syklus")
    ax3.set_ylabel(r"Normalisert residual ($\sigma_r / \hat{\sigma}$)")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="best", fontsize=7.0, ncol=1)

    # --- Panel 4: Runtime Breakdown ---
    ax4 = axes[1, 1]
    imp_times = [r.improved_ms for r in results]
    if compare_classic:
        cls_times = [r.classic_ms for r in results]
        h = 0.38
        ax4.barh(x - h / 2, cls_times, h, color="#f39c12", alpha=0.85, label="Klassisk Auto-ROF")
        bars_t = ax4.barh(x + h / 2, imp_times, h, color="#1e8449", alpha=0.90, label="Forbedret Adaptiv ROF")
        max_t = max(max(imp_times), max(cls_times), total_wall_ms)
    else:
        bars_t = ax4.barh(x, imp_times, color=colors, alpha=0.88, label="Forbedret Adaptiv ROF")
        max_t = max(max(imp_times), total_wall_ms)

    ax4.axvline(
        total_wall_ms,
        color="#d63031",
        linestyle="--",
        linewidth=1.8,
        label=f"Total parallell tid: {total_wall_ms:.0f} ms",
    )
    for bar, t_ms in zip(bars_t, imp_times):
        ax4.text(
            t_ms + max_t * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{t_ms:.0f} ms",
            va="center",
            fontsize=8,
        )

    ax4.set_yticks(x)
    ax4.set_yticklabels(labels, fontsize=8.5)
    ax4.invert_yaxis()
    ax4.set_xlabel("Tid (ms)")
    ax4.set_xlim(0, max_t * 1.22)
    ax4.set_title("Kjøretid per støytype vs. total parallell tid", fontsize=10.5, fontweight="bold")
    ax4.grid(axis="x", linestyle="--", alpha=0.4)
    ax4.legend(loc="lower right", fontsize=8.5)

    avg_imp_gain = float(np.mean([r.improved_psnr - r.noisy_psnr for r in results]))
    avg_cls_gain = float(np.mean([r.classic_psnr - r.noisy_psnr for r in results]))
    sum_cpu = sum(r.improved_ms + (r.classic_ms if compare_classic else 0.0) for r in results)
    speedup = sum_cpu / max(total_wall_ms, 1e-6)
    fig.suptitle(
        f"Forbedret ROF Grafresultater — Snitt gevinst: {avg_imp_gain:+.2f} dB "
        f"(Klassisk: {avg_cls_gain:+.2f} dB, netto {avg_imp_gain - avg_cls_gain:+.2f} dB) | "
        f"Speedup: {speedup:.1f}x ({total_wall_ms:.0f} ms)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def launch_gui(initial_image_path: Optional[str] = None, initial_strength: float = 0.12) -> None:
    """Launch the Tkinter + Matplotlib tabbed interactive application."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.title("Forbedret Adaptiv ROF — 8 støytyper parallelt (Bilder + Grafer)")
    root.geometry("1520x950")

    state = {
        "clean": (
            load_image(initial_image_path)
            if initial_image_path
            else generate_test_image(256, channels=3).astype(np.float32)
        ),
        "path": initial_image_path or "Syntetisk testbilde (256x256)",
        "running": False,
        "last_results": None,
        "last_wall_ms": 0.0,
    }

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.TOP, fill=tk.X)

    btn_upload = ttk.Button(ctrl, text="Last opp bilde...")
    btn_upload.pack(side=tk.LEFT, padx=(0, 8))

    btn_run = ttk.Button(ctrl, text="Kjør 8 støytyper parallelt")
    btn_run.pack(side=tk.LEFT, padx=(0, 8))

    btn_save = ttk.Button(ctrl, text="Lagre bilder + grafer")
    btn_save.pack(side=tk.LEFT, padx=(0, 12))

    ttk.Label(ctrl, text="Støystyrke:").pack(side=tk.LEFT)
    strength_var = tk.DoubleVar(value=initial_strength)
    strength_lbl = ttk.Label(ctrl, text=f"{initial_strength:.2f}", width=5)

    def _on_slider(_val: str) -> None:
        strength_lbl.config(text=f"{strength_var.get():.2f}")

    slider = ttk.Scale(
        ctrl,
        from_=0.04,
        to=0.30,
        variable=strength_var,
        orient=tk.HORIZONTAL,
        length=130,
        command=_on_slider,
    )
    slider.pack(side=tk.LEFT, padx=4)
    strength_lbl.pack(side=tk.LEFT, padx=(0, 10))

    compare_var = tk.BooleanVar(value=True)
    chk_cmp = ttk.Checkbutton(ctrl, text="Sammenlign med Klassisk ROF", variable=compare_var)
    chk_cmp.pack(side=tk.LEFT, padx=(0, 10))

    mode_var = tk.BooleanVar(value=True)
    chk_proc = ttk.Checkbutton(ctrl, text="Flerkjerne-prosesser", variable=mode_var)
    chk_proc.pack(side=tk.LEFT, padx=(0, 10))

    status_var = tk.StringVar(value=f"Bilde: {state['path']}")
    ttk.Label(ctrl, textvariable=status_var).pack(side=tk.LEFT, padx=6)

    notebook = ttk.Notebook(root)
    notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    tab_images = ttk.Frame(notebook)
    tab_graphs = ttk.Frame(notebook)
    notebook.add(tab_images, text="Bilder (8 støytyper)")
    notebook.add(tab_graphs, text="Grafer & Sammenligning")

    fig_img = Figure(figsize=(16, 9.2), dpi=100)
    canvas_img = FigureCanvasTkAgg(fig_img, master=tab_images)
    canvas_img.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas_img, tab_images).update()

    fig_graph = Figure(figsize=(16, 9.2), dpi=100)
    canvas_graph = FigureCanvasTkAgg(fig_graph, master=tab_graphs)
    canvas_graph.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas_graph, tab_graphs).update()

    def _run_async() -> None:
        if state["running"]:
            return
        state["running"] = True
        btn_upload.config(state=tk.DISABLED)
        btn_run.config(state=tk.DISABLED)
        btn_save.config(state=tk.DISABLED)
        status_var.set("Kjører 8 støytyper + Forbedret Adaptiv ROF parallelt...")

        clean_copy = state["clean"].copy()
        s_val = float(strength_var.get())
        use_proc = bool(mode_var.get())
        cmp_cls = bool(compare_var.get())

        def _worker() -> None:
            try:
                results, wall_ms = run_all_8_parallel(
                    clean_copy,
                    strength=s_val,
                    use_processes=use_proc,
                    compare_classic=cmp_cls,
                )

                def _update_ui() -> None:
                    state["last_results"] = results
                    state["last_wall_ms"] = wall_ms
                    render_results_figure(clean_copy, results, wall_ms, compare_classic=cmp_cls, fig=fig_img)
                    render_graphs_figure(results, wall_ms, compare_classic=cmp_cls, fig=fig_graph)
                    canvas_img.draw_idle()
                    canvas_graph.draw_idle()
                    status_var.set(
                        f"Ferdig på {wall_ms:.0f} ms | Bilde: {state['path']} "
                        f"({clean_copy.shape[1]}x{clean_copy.shape[0]})"
                    )
                    state["running"] = False
                    btn_upload.config(state=tk.NORMAL)
                    btn_run.config(state=tk.NORMAL)
                    btn_save.config(state=tk.NORMAL)

                root.after(0, _update_ui)
            except Exception as exc:
                def _on_err() -> None:
                    messagebox.showerror("Feil under kjøring", str(exc))
                    status_var.set("Feil oppstod.")
                    state["running"] = False
                    btn_upload.config(state=tk.NORMAL)
                    btn_run.config(state=tk.NORMAL)
                    btn_save.config(state=tk.NORMAL)

                root.after(0, _on_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _upload_image() -> None:
        path = filedialog.askopenfilename(
            title="Velg bilde",
            filetypes=[
                ("Bilder", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("Alle filer", "*.*"),
            ],
        )
        if not path:
            return
        try:
            state["clean"] = load_image(path)
            state["path"] = os.path.basename(path)
            status_var.set(f"Lastet: {state['path']} — kjører...")
            _run_async()
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne bilde", str(exc))

    def _save_outputs() -> None:
        if state["last_results"] is None:
            return
        out_dir = filedialog.askdirectory(title="Velg mappe for lagring")
        if not out_dir:
            return
        fig_img.savefig(os.path.join(out_dir, "rof_improved_8noise_results.png"), dpi=150)
        fig_graph.savefig(os.path.join(out_dir, "rof_improved_8noise_graphs.png"), dpi=150)
        status_var.set(f"Lagret til {out_dir}")

    btn_upload.config(command=_upload_image)
    btn_run.config(command=_run_async)
    btn_save.config(command=_save_outputs)

    root.after(100, _run_async)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forbedret Adaptiv ROF på 8 støytyper parallelt med bildeopplasting."
    )
    parser.add_argument("--image", type=str, default=None, help="Sti til bildefil")
    parser.add_argument("--strength", type=float, default=0.12, help="Støystyrke (default 0.12)")
    parser.add_argument("--max-dim", type=int, default=1024, help="Maks bildedimensjon")
    parser.add_argument("--no-compare", action="store_true", help="Kun kjør forbedret versjon (raskest)")
    parser.add_argument("--no-gui", action="store_true", help="Lagre bilder og grafer til PNG uten GUI")
    args = parser.parse_args()

    compare_cls = not args.no_compare

    if args.no_gui:
        clean = (
            load_image(args.image, max_dim=args.max_dim)
            if args.image
            else generate_test_image(256, channels=3).astype(np.float32)
        )
        results, wall_ms = run_all_8_parallel(
            clean, strength=args.strength, use_processes=True, compare_classic=compare_cls
        )
        print(f"Total parallel wall time: {wall_ms:.1f} ms")
        for r in results:
            print(
                f"  {r.name:22s} | Noisy: {r.noisy_psnr:5.2f} | "
                f"Classic: {r.classic_psnr:5.2f} | Improved: {r.improved_psnr:5.2f} "
                f"({r.improved_psnr - r.classic_psnr:+6.2f} dB) | "
                f"{r.regime_label:24s} | {r.improved_ms:6.1f} ms"
            )
        fig_img = render_results_figure(clean, results, wall_ms, compare_classic=compare_cls)
        fig_img.savefig("rof_improved_8noise_results.png", dpi=150)
        fig_graph = render_graphs_figure(results, wall_ms, compare_classic=compare_cls)
        fig_graph.savefig("rof_improved_8noise_graphs.png", dpi=150)
        print("Saved rof_improved_8noise_results.png and rof_improved_8noise_graphs.png")
    else:
        launch_gui(initial_image_path=args.image, initial_strength=args.strength)


if __name__ == "__main__":
    main()
