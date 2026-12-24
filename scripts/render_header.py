#!/usr/bin/env python3
"""Render clean dark-mode editorial repository banner `assets/header.jpg` (zero badges, zero clutter)."""

from __future__ import annotations

import pathlib

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]


def render_header(out_jpg: pathlib.Path) -> None:
    fig = plt.figure(figsize=(16.0, 4.8), dpi=150, facecolor="#0B0F17")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B0F17")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 4.8)
    ax.axis("off")

    # Subtle architectural silicon grid
    for gx in np.linspace(0.5, 15.5, 31):
        ax.plot([gx, gx], [0.2, 4.6], color="#131C2E", lw=0.6, zorder=1)
    for gy in np.linspace(0.4, 4.4, 9):
        ax.plot([0.2, 15.8], [gy, gy], color="#131C2E", lw=0.6, zorder=1)

    # Soft radial glow behind right-hand WTP convexity curves
    yy, xx = np.mgrid[0:4.8:240j, 0:16.0:800j]
    glow1 = np.exp(-((xx - 12.4) ** 2 / 7.5 + (yy - 2.3) ** 2 / 3.2))
    glow2 = np.exp(-((xx - 14.2) ** 2 / 4.8 + (yy - 3.4) ** 2 / 2.2))
    rgba = np.zeros((240, 800, 4), dtype=np.float32)
    rgba[..., 0] = 0.06 * glow1 + 0.95 * 0.14 * glow2
    rgba[..., 1] = 0.72 * 0.16 * glow1 + 0.30 * 0.10 * glow2
    rgba[..., 2] = 0.95 * 0.20 * glow1 + 0.50 * 0.14 * glow2
    rgba[..., 3] = np.clip(0.55 * glow1 + 0.40 * glow2, 0.0, 0.55)
    ax.imshow(rgba, extent=(0.0, 16.0, 0.0, 4.8), origin="lower", aspect="auto", zorder=2)

    # Right-hand panel: Capps-Dranove-Satterthwaite WTP(s) = -ln(1 - min(s, s_cap))
    px0, px1 = 9.65, 15.35
    py0, py1 = 0.80, 4.05
    ax.plot([px0, px1], [py0, py0], color="#334155", lw=1.1, zorder=3)
    ax.plot([px0, px0], [py0, py1], color="#334155", lw=1.1, zorder=3)

    s_grid = np.linspace(0.0, 0.9999, 800)
    y_max = 7.4
    curves = [
        ("s_cap = 0.999", 0.999, "#A78BFA"),
        ("s_cap = 0.99", 0.99, "#10B981"),
        ("s_cap = 0.95", 0.95, "#38BDF8"),
    ]
    for label, sc, col in curves:
        wtp = -np.log(1.0 - np.minimum(s_grid, sc))
        xs = px0 + s_grid * (px1 - px0)
        ys = py0 + (wtp / y_max) * (py1 - py0)
        ax.plot(xs, ys, color=col, lw=5.2, alpha=0.14, zorder=4)
        ax.plot(xs, ys, color=col, lw=2.2, alpha=0.96, zorder=5)
        ax.text(
            px1 - 0.12,
            ys[-1] + 0.06,
            label,
            ha="right",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=col,
            family="DejaVu Sans Mono",
            zorder=6,
        )

    # Highlight superadditive merger ΔWTP gap between s_a=0.40, s_b=0.40 and s_a+s_b=0.80
    sa, sb = 0.40, 0.40
    w_sum = -np.log(1.0 - (sa + sb))
    w_lin = 2.0 * (-np.log(1.0 - sa))
    x_m = px0 + (sa + sb) * (px1 - px0)
    y_lin = py0 + (w_lin / y_max) * (py1 - py0)
    y_sum = py0 + (w_sum / y_max) * (py1 - py0)
    ax.plot([x_m, x_m], [y_lin, y_sum], color="#F43F5E", lw=2.2, ls="--", zorder=6)
    ax.scatter([x_m, x_m], [y_lin, y_sum], s=26, color="#F43F5E", zorder=7)
    ax.annotate(
        "ΔWTP > 0\n(Merger Leverage)",
        xy=(x_m, (y_lin + y_sum) / 2.0),
        xytext=(x_m - 1.55, y_sum + 0.52),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#FB7185",
        arrowprops=dict(arrowstyle="->", color="#F43F5E", lw=1.1, connectionstyle="arc3,rad=-0.15"),
        zorder=7,
    )

    ax.text(
        (px0 + px1) / 2.0,
        py0 - 0.26,
        r"ZIP-Code Hospital Share $s_{zj}$  ($0 \rightarrow 1$)",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#64748B",
    )
    ax.text(
        px0 - 0.18,
        (py0 + py1) / 2.0,
        r"$-\ln(1 - \tilde{s}_{zj})$",
        ha="right",
        va="center",
        rotation=90,
        fontsize=8.6,
        color="#64748B",
    )

    # Left-hand typography
    ax.text(
        0.72,
        3.58,
        "RAW APPLE SILICON  •  ARM64 + 128-BIT NEON FP64",
        fontsize=9.2,
        fontweight="bold",
        color="#10B981",
        family="DejaVu Sans Mono",
        zorder=6,
    )
    ax.text(
        0.70,
        2.55,
        "hospwtp-silicon",
        fontsize=43,
        fontweight="bold",
        color="#F8FAFC",
        family="DejaVu Sans",
        zorder=6,
    )
    ax.text(
        0.72,
        1.78,
        "Capps–Dranove–Satterthwaite Hospital Merger WTP,",
        fontsize=14.2,
        color="#CBD5E1",
        zorder=6,
    )
    ax.text(
        0.72,
        1.30,
        "Patient Diversion Ratios & FTC/DOJ 2023 ΔHHI Screening",
        fontsize=14.2,
        color="#94A3B8",
        zorder=6,
    )

    pills = [
        ("16.2 KiB Mach-O", "#10B981"),
        ("Zero libc / libm", "#38BDF8"),
        ("CMS HSAF 2025", "#A78BFA"),
        ("48,413 US Pairs", "#F59E0B"),
    ]
    cx = 0.72
    for txt, col in pills:
        ax.text(
            cx,
            0.58,
            txt,
            fontsize=8.8,
            fontweight="bold",
            color=col,
            family="DejaVu Sans Mono",
            bbox=dict(
                boxstyle="round,pad=0.35,rounding_size=0.18",
                facecolor="#111827",
                edgecolor=col,
                linewidth=0.9,
            ),
            zorder=6,
        )
        cx += len(txt) * 0.118 + 0.48

    tmp_png = out_jpg.with_suffix(".tmp.png")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp_png, dpi=150, facecolor="#0B0F17")
    plt.close(fig)

    img = Image.open(tmp_png).convert("RGB")
    img.save(out_jpg, format="JPEG", quality=93, optimize=True)
    tmp_png.unlink()
    print(f"Wrote {out_jpg.relative_to(ROOT)} ({img.size[0]}x{img.size[1]}, {out_jpg.stat().st_size:,} B)")


if __name__ == "__main__":
    render_header(ROOT / "assets" / "header.jpg")
