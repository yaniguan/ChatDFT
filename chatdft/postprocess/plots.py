"""Workflow 10C: Publication-Quality Catalysis & Electrochemistry Figure Generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chatdft.storage import SurfaceChargingFit  # noqa: E402

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def plot_free_energy_diagram(
    series_list: Sequence[Dict[str, Any]],
    out_path: Path | str,
    *,
    title: str = "Free Energy Diagram",
    ylabel: str = "ΔG (eV)",
) -> Path:
    """Plot 1 or more reaction free energy profiles with horizontal plateaus + smooth cubic TS peaks.

    Each item in `series_list`:
      `{"name": "Pt(111) @ 0 V", "labels": [...], "energies": [...], "barriers": [None, 0.55, ...]}`
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    plateau_half = 0.28
    max_len = 0
    tick_labels: List[str] = []

    for s_idx, ser in enumerate(series_list):
        color = ser.get("color") or PALETTE[s_idx % len(PALETTE)]
        energies = [float(x) for x in ser["energies"]]
        barriers = ser.get("barriers") or [None] * max(0, len(energies) - 1)
        if len(energies) > max_len:
            max_len = len(energies)
            tick_labels = [str(lbl) for lbl in ser.get("labels", [f"S{i}" for i in range(len(energies))])]

        for i, g_val in enumerate(energies):
            x_left = i - plateau_half
            x_right = i + plateau_half
            lbl = ser.get("name", f"Path {s_idx + 1}") if i == 0 else None
            ax.plot([x_left, x_right], [g_val, g_val], color=color, lw=2.8, solid_capstyle="round", label=lbl)

            if i < len(energies) - 1:
                g_next = energies[i + 1]
                x0 = x_right
                x1 = (i + 1) - plateau_half
                bar = barriers[i] if i < len(barriers) else None
                if bar is not None and float(bar) > max(0.0, g_next - g_val) + 1e-3:
                    # Smooth quadratic/cosine saddle curve peaking at g_val + bar
                    g_ts = g_val + float(bar)
                    t = np.linspace(0.0, 1.0, 50)
                    xs = x0 + (x1 - x0) * t
                    # Smooth bell interpolation passing exactly through (0, g_val), (0.5, g_ts), (1, g_next)
                    ys = (
                        g_val * (1 - t)
                        + g_next * t
                        + (g_ts - 0.5 * (g_val + g_next)) * (np.sin(np.pi * t) ** 2)
                    )
                    ax.plot(xs, ys, color=color, lw=1.6, linestyle="-")
                    ax.scatter([0.5 * (x0 + x1)], [g_ts], color=color, marker="^", s=30, zorder=5)
                else:
                    ax.plot([x0, x1], [g_val, g_next], color=color, lw=1.3, linestyle="--", alpha=0.8)

    ax.axhline(0.0, color="gray", lw=0.8, linestyle=":")
    ax.set_xticks(range(max_len))
    ax.set_xticklabels(tick_labels, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(series_list) > 1 or any(s.get("name") for s in series_list):
        ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.22)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out


def plot_surface_charging_overlay(
    fits: Sequence[SurfaceChargingFit],
    out_path: Path | str,
    *,
    u_min_V: float = -1.5,
    u_max_V: float = 1.0,
    scale: str = "SHE",
) -> Path:
    """Overlay multiple Surface Charging G(U) parabolas for direct comparison."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    u_grid = np.linspace(u_min_V, u_max_V, 160)

    for idx, fit in enumerate(fits):
        color = PALETTE[idx % len(PALETTE)]
        if scale.upper() == "RHE":
            ys = [fit.eval_g_rhe(float(u)) for u in u_grid]
            pzc = fit.pzc_rhe_V
        else:
            ys = [fit.eval_g_she(float(u)) for u in u_grid]
            pzc = fit.pzc_she_V
        # Plot relative to each state's PZC energy if wildly different stoichiometries, or raw G(U)
        ax.plot(u_grid, ys, color=color, lw=2.2, label=f"{fit.label} (PZC={pzc:.2f} V)")
        if fit.points:
            key_u = "u_rhe_V" if scale.upper() == "RHE" else "u_she_V"
            ax.scatter(
                [p[key_u] for p in fit.points],
                [p["grand_energy_G_eV"] for p in fit.points],
                color=color,
                s=32,
            )

    ax.set_xlabel(f"Potential U vs {scale.upper()} (V)")
    ax.set_ylabel("Grand Canonical Free Energy G (eV)")
    ax.set_title("Electrochemical Surface Charging Parabolas")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.22)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out


def plot_pdos_profile(dos_data: Dict[str, Any], out_path: Path | str, title: str = "Projected DOS") -> Path:
    """Plot total DOS and d-band PDOS with marked Fermi level and d-band center ε_d."""
    energies = np.array(dos_data["energies_eV"], dtype=float)
    tot = np.array(dos_data["total_dos"], dtype=float)
    d_dos = np.array(dos_data.get("d_dos") or [], dtype=float)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    mask = (energies >= -10.0) & (energies <= 5.0)
    ax.plot(energies[mask], tot[mask], color="#7f7f7f", lw=1.2, alpha=0.65, label="Total DOS")
    if d_dos.size == energies.size:
        ax.fill_between(energies[mask], 0.0, d_dos[mask], color="#1f77b4", alpha=0.35, label="d-band PDOS")
        ax.plot(energies[mask], d_dos[mask], color="#1f77b4", lw=1.6)
    if dos_data.get("d_band_center_eV") is not None:
        ed = float(dos_data["d_band_center_eV"])
        ax.axvline(ed, color="#d62728", linestyle="--", lw=1.6, label=f"ε_d = {ed:.2f} eV")
    ax.axvline(0.0, color="black", linestyle=":", lw=1.1, label="$E_F$")
    ax.set_xlabel("$E - E_F$ (eV)")
    ax.set_ylabel("DOS (states / eV)")
    ax.set_title(title)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=240)
    plt.close(fig)
    return out
