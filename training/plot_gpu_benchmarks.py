"""Generate publication-grade 4-panel Hoffman2 GPU Training Benchmark Figure from models/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sci = json.loads((REPO_ROOT / "models" / "science_models_summary.json").read_text(encoding="utf-8"))
    lora = json.loads((REPO_ROOT / "models" / "intent_lora" / "qwen_lora_benchmark.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Catalysis Intent Parsing (30 Held-Out Cases)
    ax = axes[0, 0]
    labels = ["GPT-4o-mini\n(0-shot)", "Qwen2.5-7B\n(0-shot)", "Wave 1 LoRA\n(r=16, L40S)", "Wave 2 LoRA\n(r=32, Blackwell)"]
    comp = lora["benchmark_comparison"]
    field_acc = [
        comp["gpt4o_mini_baseline"]["field_accuracy"] * 100,
        comp["qwen25_7b_zero_shot"]["field_accuracy"] * 100,
        comp["qwen25_7b_chatdft_lora_wave1"]["field_accuracy"] * 100,
        comp["qwen25_7b_chatdft_lora"]["field_accuracy"] * 100,
    ]
    crit_em = [
        comp["gpt4o_mini_baseline"]["critical_em_rate"] * 100,
        comp["qwen25_7b_zero_shot"]["critical_em_rate"] * 100,
        comp["qwen25_7b_chatdft_lora_wave1"]["critical_em_rate"] * 100,
        comp["qwen25_7b_chatdft_lora"]["critical_em_rate"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, field_acc, w, label="Field Accuracy (%)", color="#2563EB", edgecolor="none", zorder=3)
    b2 = ax.bar(x + w / 2, crit_em, w, label="Critical Exact Match (%)", color="#0D9488", edgecolor="none", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. Structured Catalysis Intent Parsing (30 Held-Out Cases)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Surface Adsorption GNNs (Wave 1 vs Wave 2 Test MAE)
    ax = axes[0, 1]
    w1_map = {
        "MLP": 0.2928,
        "SchNet": 0.1503,
        "MPNN": 0.2770,
        "SE(3)-Single": 0.1059,
        "DimeNet": 0.1289,
        "GAT": 0.1322,
        "SE(3) 5-Ens": 0.1346,
    }
    arch_by_name = {a["model_name"]: a["test_mae"] for a in sci["gnn_surrogates"]["architectures"]}
    w2_map = {
        "MLP": arch_by_name["mlp"],
        "SchNet": arch_by_name["schnet"],
        "MPNN": arch_by_name["mpnn"],
        "SE(3)-Single": arch_by_name["se3_transformer"],
        "DimeNet": arch_by_name["dimenet"],
        "GAT": arch_by_name["gat"],
        "SE(3) 5-Ens": sci["gnn_surrogates"]["se3_5seed_ensemble_combined"]["ensemble_test_mae_eV"],
    }
    g_names = list(w2_map.keys())
    gx = np.arange(len(g_names))
    ax.bar(gx - w / 2, [w1_map[k] for k in g_names], w, label="Wave 1 (2k Slabs, L40S)", color="#94A3B8", zorder=3)
    b_w2 = ax.bar(gx + w / 2, [w2_map[k] for k in g_names], w, label="Wave 2 (6k Pure+Alloy, Blackwell)", color="#EA580C", zorder=3)
    for b in b_w2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9A3412")
    ax.set_ylim(0, 0.34)
    ax.set_xticks(gx)
    ax.set_xticklabels(g_names, fontsize=8.3, rotation=15)
    ax.set_ylabel("Test MAE (eV, lower is better)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Surface Adsorption Energy GNN Surrogates (R² up to 0.993)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel C: Trimodal InfoNCE Grounder ROC-AUC & Qwen2.5-7B Validation Loss
    ax = axes[1, 0]
    gr = sci["hypothesis_grounder"]
    auc_labels = ["Frozen Random\nProjection", "Wave 1 InfoNCE\n(L40S)", "Wave 2 InfoNCE v2\n(N-Gram + Masking)"]
    auc_vals = [0.6094, gr["wave1_infonce_auc"], gr["trained_infonce_auc"]]
    bars_c = ax.bar(np.arange(3), auc_vals, width=0.48, color=["#CBD5E1", "#6366F1", "#4F46E5"], zorder=3)
    for b in bars_c:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E1B4B")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(auc_labels, fontsize=8.8)
    ax.set_ylabel("Held-Out Cross-Domain ROC-AUC", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Trimodal Hypothesis–Network–ΔG Grounder (5 Domains)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # Panel D: SCF Remaining-Step Error & SurfaceChargingNet U_PZC Error Reduction
    ax = axes[1, 1]
    scf = sci["scf_predictor"]
    sc = sci["sc_surrogate"]
    metrics_lbl = [
        "SCF Step MAE\n(OLS Baseline)",
        "SCF Step MAE\n(Wave 2 Neural+FFT)",
        "U_PZC Error ×10\n(Mean Baseline, dV)",
        "U_PZC Error ×10\n(SurfaceChargingNet, dV)",
    ]
    metrics_v = [
        scf["ols_baseline_step_mae"],
        scf["remaining_step_mae"],
        sc["baseline_pzc_mae_V"] * 10.0,
        sc["pzc_mae_V"] * 10.0,
    ]
    colors_d = ["#94A3B8", "#059669", "#94A3B8", "#7C3AED"]
    bars_d = ax.bar(np.arange(4), metrics_v, width=0.5, color=colors_d, zorder=3)
    annots = [
        f"{scf['ols_baseline_step_mae']:.2f} steps",
        f"{scf['remaining_step_mae']:.2f} steps\n(98.6% cls)",
        f"{sc['baseline_pzc_mae_V']*1000:.0f} mV",
        f"{sc['pzc_mae_V']*1000:.1f} mV\n(R²=0.997)",
    ]
    for b, txt in zip(bars_d, annots):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.25, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 12.6)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax.set_ylabel("Test Error (lower is better)", fontsize=9.5, fontweight="bold")
    ax.set_title("D. VASP SCF Predictor & Electrochemistry SurfaceChargingNet", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    fig.suptitle(
        "ChatDFT 2.0 — UCLA Hoffman2 GPU Training Benchmarks (NVIDIA L40S 48GB → RTX PRO 6000 Blackwell 98GB)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_fig = REPO_ROOT / "docs" / "figures" / "hoffman2_gpu_benchmarks.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=180)
    print("Saved benchmark figure to", out_fig)


if __name__ == "__main__":
    main()
