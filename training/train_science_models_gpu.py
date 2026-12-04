"""GPU Training Suite 1 (Wave 2):
  1. Surface Adsorption GNNs (6 Architectures on 6,000 Pure & Bimetallic Alloy Slabs × 280 Epochs)
     + 5-Seed Upgraded `SE(3)-Transformer` (`d_scalar=96, d_vector=24, n_layers=4`) Deep Ensemble
  2. Trimodal InfoNCE `TrainableGrounder` v2 (Hashed Chemistry N-Grams + False-Negative Masking)
  3. Dual-Head `SCFTrajectoryNet` v2 (10,000 VASP SCF Trajectories × `d_hidden=96` × 180 Epochs)
  4. `SurfaceChargingNet` Grand-Canonical Electrochemistry Surrogate (5,000 VASPsol Parabolas: U_PZC, C_diff, a)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatdft.ml.sc_surrogate import SurfaceChargingNet, generate_sc_dataset  # noqa: E402
from chatdft.ml.scf_neural import (  # noqa: E402
    SCF_CLASSES,
    SCFTrajectoryNet,
    generate_synthetic_scf_dataset,
)
from science.alignment.hypothesis_grounder import (  # noqa: E402
    HypothesisGrounder,
    ReactionNetwork,
    TrainableGrounder,
)
from science.evaluation.golden_dataset import GOLDEN_BY_DOMAIN  # noqa: E402
from science.predictions.energy_predictor import (  # noqa: E402
    evaluate_ensemble_metrics,
    generate_dataset,
    samples_to_graphs,
    train_and_evaluate,
)
from science.predictions.gnn_models import list_models  # noqa: E402


def _build_grounder_triples(n_augmented: int = 1000, seed: int = 2026) -> Tuple[List[tuple], List[tuple], List[tuple]]:
    """Build stratified 5-domain positive train/test triples + hard negative test triples."""
    rng = np.random.default_rng(seed)
    train_seeds: List[tuple] = []
    held_out_pos: List[tuple] = []

    for domain, examples in GOLDEN_BY_DOMAIN.items():
        dom_triples: List[tuple] = []
        for ex in examples:
            steps = [
                {
                    "lhs": [ex.expected_intermediates[i]],
                    "rhs": [ex.expected_intermediates[i + 1]],
                    "is_ec": domain in ("co2rr", "her", "oer", "orr", "nrr"),
                }
                for i in range(len(ex.expected_intermediates) - 1)
            ]
            net = ReactionNetwork.from_dict({"intermediates": ex.expected_intermediates, "steps": steps, "ts_edges": []})
            hyp = f"{ex.query}: {ex.selectivity_notes or ('Pathway via ' + ' -> '.join(ex.expected_intermediates[:4]))}"
            dom_triples.append((hyp, net, list(ex.expected_dG_profile)))
        n_hold = 2 if len(dom_triples) >= 5 else 1
        train_seeds.extend(dom_triples[:-n_hold])
        held_out_pos.extend(dom_triples[-n_hold:])

    train_triples: List[tuple] = []
    paraphrase_prefixes = [
        "Mechanistic hypothesis:",
        "DFT free energy pathway shows",
        "Proposed surface reaction network:",
        "Proton-coupled electron transfer analysis:",
        "Elementary steps on catalyst surface:",
        "Rate-determining step and intermediates:",
    ]
    for i in range(n_augmented):
        h0, net0, dg0 = train_seeds[i % len(train_seeds)]
        pref = paraphrase_prefixes[i % len(paraphrase_prefixes)]
        noisy_dg = [round(float(x + rng.normal(0.0, 0.035)), 3) if idx > 0 else 0.0 for idx, x in enumerate(dg0)]
        # Drop explicit intermediate leak half the time so text encoder learns domain/reaction semantics too
        if i % 2 == 0:
            h_aug = f"{pref} {h0} (intermediates: {', '.join(net0.intermediates[:3])})"
        else:
            h_aug = f"{pref} {h0}"
        train_triples.append((h_aug, net0, noisy_dg))

    held_out_neg: List[tuple] = []
    for i in range(len(held_out_pos)):
        j = (i + 3) % len(held_out_pos)
        held_out_neg.append((held_out_pos[i][0], held_out_pos[j][1], held_out_pos[j][2]))

    return train_triples, held_out_pos, held_out_neg


def train_all_gnns(out_dir: Path, device: str) -> Dict[str, Any]:
    print(f"=== [1/4] Wave 2: Training 6 GNNs (6,000 Alloy/Pure Slabs × 280 Epochs) + 5-Seed SE(3) Ensemble on {device} ===")
    gnn_dir = out_dir / "gnn_surrogates"
    gnn_dir.mkdir(parents=True, exist_ok=True)

    samples = generate_dataset(n_samples=6000, seed=2026, n_atoms=12, dopant_prob=0.35)
    rng = np.random.default_rng(2026)
    idx = rng.permutation(len(samples))
    n_tr, n_va = int(0.75 * len(samples)), int(0.125 * len(samples))

    tr_graphs = samples_to_graphs([samples[i] for i in idx[:n_tr]])
    va_graphs = samples_to_graphs([samples[i] for i in idx[n_tr : n_tr + n_va]])
    te_graphs = samples_to_graphs([samples[i] for i in idx[n_tr + n_va :]])

    arch_results: List[Dict[str, Any]] = []
    for name in list_models():
        ckpt = gnn_dir / f"{name}.pt"
        extra_kw = {"d_scalar": 96, "d_vector": 24, "n_layers": 4} if name == "se3_transformer" else {}
        _, res = train_and_evaluate(
            name,
            tr_graphs,
            va_graphs,
            te_graphs,
            n_epochs=280,
            lr=1.5e-3,
            batch_size=48,
            device=device,
            save_path=ckpt,
            seed=2026,
            **extra_kw,
        )
        print(
            f"  [GNN v2] {name:16s} | test_MAE={res.test_mae:.4f} eV | R²={res.test_r2:.4f} | params={res.n_params:,} | {res.train_time_s:.1f}s",
            flush=True,
        )
        d = asdict(res)
        d["loss_curve"] = d["loss_curve"][::20]
        arch_results.append(d)

    # Train 5-seed upgraded SE(3)-Transformer Deep Ensemble & evaluate true ensemble average
    ens_ckpts: List[Path] = []
    ens_member_maes: List[float] = []
    for ens_i, seed_val in enumerate((101, 202, 303, 404, 505)):
        ckpt_e = gnn_dir / f"se3_ensemble_{ens_i}.pt"
        _, r_e = train_and_evaluate(
            "se3_transformer",
            tr_graphs,
            va_graphs,
            te_graphs,
            n_epochs=280,
            lr=1.5e-3,
            batch_size=48,
            device=device,
            save_path=ckpt_e,
            seed=seed_val,
            d_scalar=96,
            d_vector=24,
            n_layers=4,
        )
        ens_ckpts.append(ckpt_e)
        ens_member_maes.append(r_e.test_mae)
        print(f"  [SE3 Ensemble #{ens_i}] seed={seed_val} | member_MAE={r_e.test_mae:.4f} eV", flush=True)

    ens_eval = evaluate_ensemble_metrics(ens_ckpts, te_graphs, batch_size=48, device=device)
    print(
        f"  ==> [5-Seed SE(3) Ensemble Combined] test_MAE={ens_eval['ensemble_test_mae_eV']:.4f} eV | "
        f"R²={ens_eval['ensemble_test_r2']:.4f} | 90%_CI_coverage={ens_eval['calibrated_90pct_coverage']*100:.1f}%",
        flush=True,
    )

    arch_results.sort(key=lambda r: r["test_mae"])
    summary = {
        "wave": 2,
        "n_structures": len(samples),
        "includes_bimetallic_doped_slabs": True,
        "split": {"train": len(tr_graphs), "val": len(va_graphs), "test": len(te_graphs)},
        "best_architecture": arch_results[0]["model_name"],
        "best_test_mae_eV": arch_results[0]["test_mae"],
        "best_test_r2": arch_results[0]["test_r2"],
        "se3_ensemble_mean_mae_eV": round(float(np.mean(ens_member_maes)), 5),
        "se3_5seed_ensemble_combined": ens_eval,
        "wave1_best_test_mae_eV": 0.10585,
        "architectures": arch_results,
    }
    (gnn_dir / "gnn_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_hypothesis_grounder(out_dir: Path, device: str) -> Dict[str, Any]:
    print(f"\n=== [2/4] Wave 2: Training Trimodal InfoNCE Hypothesis Grounder v2 on {device} ===")
    gr_dir = out_dir / "hypothesis_grounder"
    gr_dir.mkdir(parents=True, exist_ok=True)

    tr_triples, te_pos, te_neg = _build_grounder_triples(n_augmented=1000, seed=2026)

    frozen = HypothesisGrounder(d_embed=128)
    f_pos = [frozen.score(h, n, dg) for h, n, dg in te_pos]
    f_neg = [frozen.score(h, n, dg) for h, n, dg in te_neg]
    baseline_auc = sum(1 for sp in f_pos for sn in f_neg if sp > sn) / max(len(f_pos) * len(f_neg), 1)

    t0 = time.perf_counter()
    torch.manual_seed(2026)
    grounder = TrainableGrounder(d_embed=128, temperature=0.07, device=device)
    loss_curve = grounder.train(tr_triples, n_epochs=240, lr=1.2e-3, batch_size=40)
    elapsed = round(time.perf_counter() - t0, 2)

    trained_auc = grounder.compute_auc(te_pos, te_neg)
    ckpt_path = gr_dir / "hypothesis_grounder.pt"
    grounder.save(str(ckpt_path))
    print(
        f"  [InfoNCE Grounder v2] loss {loss_curve[0]:.3f} -> {loss_curve[-1]:.4f} | "
        f"AUC: {baseline_auc:.4f} (frozen) -> {trained_auc:.4f} (Wave 2 vs 0.7812 Wave 1) in {elapsed:.1f}s",
        flush=True,
    )

    summary = {
        "wave": 2,
        "train_triples": len(tr_triples),
        "held_out_pairs": len(te_pos) + len(te_neg),
        "frozen_baseline_auc": round(float(baseline_auc), 4),
        "wave1_infonce_auc": 0.7812,
        "trained_infonce_auc": round(float(trained_auc), 4),
        "initial_loss": round(float(loss_curve[0]), 4),
        "final_loss": round(float(loss_curve[-1]), 4),
        "train_time_s": elapsed,
        "checkpoint": str(ckpt_path),
    }
    (gr_dir / "grounder_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_scf_predictor(out_dir: Path, device: str) -> Dict[str, Any]:
    print(f"\n=== [3/4] Wave 2: Training Neural+FFT SCF Predictor v2 (10,000 Trajectories, d_hidden=96) on {device} ===")
    scf_dir = out_dir / "scf_predictor"
    scf_dir.mkdir(parents=True, exist_ok=True)

    data = generate_synthetic_scf_dataset(n_samples=10000, prefix_steps=22, seed=2026)
    n_tot = len(data["cls"])
    n_tr, n_va = int(0.75 * n_tot), int(0.125 * n_tot)

    dev = torch.device(device)
    seq_t = torch.from_numpy(data["seq"]).to(dev)
    st_t = torch.from_numpy(data["stats"]).to(dev)
    cls_t = torch.from_numpy(data["cls"]).to(dev)
    rem_t = torch.from_numpy(data["rem_steps"]).to(dev)

    ols_rem_preds = []
    for i in range(n_tr + n_va, n_tot):
        slope = float(data["stats"][i, 3])
        gap = float(data["stats"][i, 8] * 6.0)
        est = gap / max(-slope, 0.02) if slope < -0.005 else 100.0
        ols_rem_preds.append(np.clip(est, 0.0, 120.0))
    baseline_step_mae = float(np.mean(np.abs(np.array(ols_rem_preds) - data["rem_steps"][n_tr + n_va :])))

    torch.manual_seed(2026)
    net = SCFTrajectoryNet(d_hidden=96, n_classes=len(SCF_CLASSES)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state = None
    batch_size = 96

    for epoch in range(180):
        net.train()
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            logits, step_pred = net(seq_t[idx], st_t[idx])
            loss_cls = F.cross_entropy(logits, cls_t[idx])
            loss_reg = F.smooth_l1_loss(step_pred, rem_t[idx], beta=1.5)
            loss = loss_cls + 0.08 * loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if (epoch + 1) % 5 == 0:
            net.eval()
            with torch.no_grad():
                v_log, v_rem = net(seq_t[n_tr : n_tr + n_va], st_t[n_tr : n_tr + n_va])
                v_score = float(F.cross_entropy(v_log, cls_t[n_tr : n_tr + n_va]).item()) + 0.05 * float(
                    (v_rem - rem_t[n_tr : n_tr + n_va]).abs().mean().item()
                )
                if v_score < best_val:
                    best_val = v_score
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(dev)
    elapsed = round(time.perf_counter() - t0, 2)

    net.eval()
    with torch.no_grad():
        te_log, te_rem = net(seq_t[n_tr + n_va :], st_t[n_tr + n_va :])
        pred_cls = te_log.argmax(dim=-1)
        cls_acc = float((pred_cls == cls_t[n_tr + n_va :]).float().mean().item())
        slosh_true = cls_t[n_tr + n_va :] == 1
        slosh_pred = pred_cls == 1
        slosh_acc = float((slosh_true == slosh_pred).float().mean().item())
        step_mae = float((te_rem - rem_t[n_tr + n_va :]).abs().mean().item())

    ckpt_path = scf_dir / "scf_predictor.pt"
    torch.save(
        {
            "d_hidden": 96,
            "classes": SCF_CLASSES,
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "metrics": {"test_5way_accuracy": cls_acc, "sloshing_accuracy": slosh_acc, "step_mae": step_mae},
        },
        ckpt_path,
    )
    print(
        f"  [SCF Neural+FFT v2] 5-class acc={cls_acc*100:.2f}% | sloshing acc={slosh_acc*100:.2f}% | "
        f"step MAE={step_mae:.3f} (vs Wave 1 1.762, OLS {baseline_step_mae:.2f}) in {elapsed:.1f}s",
        flush=True,
    )
    summary = {
        "wave": 2,
        "n_trajectories": n_tot,
        "d_hidden": 96,
        "test_5way_accuracy": round(cls_acc, 4),
        "sloshing_detection_accuracy": round(slosh_acc, 4),
        "remaining_step_mae": round(step_mae, 3),
        "wave1_step_mae": 1.762,
        "ols_baseline_step_mae": round(baseline_step_mae, 3),
        "train_time_s": elapsed,
        "checkpoint": str(ckpt_path),
    }
    (scf_dir / "scf_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_surface_charging_surrogate(out_dir: Path, device: str) -> Dict[str, Any]:
    print(f"\n=== [4/4] Wave 2 NEW: Training SurfaceChargingNet (5,000 GC-DFT VASPsol Parabolas) on {device} ===")
    sc_dir = out_dir / "sc_surrogate"
    sc_dir.mkdir(parents=True, exist_ok=True)

    ds = generate_sc_dataset(n_samples=5000, seed=2026)
    n_tot = len(ds["X"])
    n_tr, n_va = int(0.75 * n_tot), int(0.125 * n_tot)

    dev = torch.device(device)
    x_t = torch.from_numpy(ds["X"]).to(dev)
    y_t = torch.from_numpy(ds["Y"]).to(dev)

    # Mean-predictor baseline on test split
    tr_mean = y_t[:n_tr].mean(dim=0, keepdim=True)
    base_pzc_mae = float((y_t[n_tr + n_va :, 0] - tr_mean[0, 0]).abs().mean().item())
    base_cap_mae = float((y_t[n_tr + n_va :, 1] - tr_mean[0, 1]).abs().mean().item())

    torch.manual_seed(2026)
    net = SurfaceChargingNet(d_in=x_t.shape[1], d_hidden=128).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state = None
    batch_size = 64

    for epoch in range(200):
        net.train()
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            pred = net(x_t[idx])
            loss = (
                F.smooth_l1_loss(pred[:, 0], y_t[idx, 0], beta=0.05)
                + 0.08 * F.smooth_l1_loss(pred[:, 1], y_t[idx, 1], beta=0.5)
                + 0.5 * F.smooth_l1_loss(pred[:, 2], y_t[idx, 2], beta=0.05)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if (epoch + 1) % 5 == 0:
            net.eval()
            with torch.no_grad():
                vp = net(x_t[n_tr : n_tr + n_va])
                v_loss = float((vp[:, 0] - y_t[n_tr : n_tr + n_va, 0]).abs().mean().item()) + 0.02 * float(
                    (vp[:, 1] - y_t[n_tr : n_tr + n_va, 1]).abs().mean().item()
                )
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(dev)
    elapsed = round(time.perf_counter() - t0, 2)

    net.eval()
    with torch.no_grad():
        tp = net(x_t[n_tr + n_va :])
        yt = y_t[n_tr + n_va :]
        pzc_mae = float((tp[:, 0] - yt[:, 0]).abs().mean().item())
        cap_mae = float((tp[:, 1] - yt[:, 1]).abs().mean().item())
        curv_mae = float((tp[:, 2] - yt[:, 2]).abs().mean().item())
        ss_res = float(((yt[:, 0] - tp[:, 0]) ** 2).sum().item())
        ss_tot = float(((yt[:, 0] - yt[:, 0].mean()) ** 2).sum().item()) + 1e-12
        pzc_r2 = 1.0 - ss_res / ss_tot

    ckpt_path = sc_dir / "sc_surrogate.pt"
    torch.save(
        {
            "d_in": int(x_t.shape[1]),
            "d_hidden": 128,
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "metrics": {
                "pzc_mae_V": pzc_mae,
                "pzc_r2": pzc_r2,
                "capacitance_mae_uF_cm2": cap_mae,
                "curvature_a_mae_eV_V2": curv_mae,
            },
        },
        ckpt_path,
    )
    print(
        f"  [SurfaceChargingNet] U_PZC MAE={pzc_mae:.4f} V (R²={pzc_r2:.4f}, vs baseline {base_pzc_mae:.3f} V) | "
        f"C_diff MAE={cap_mae:.3f} uF/cm² (vs {base_cap_mae:.2f}) in {elapsed:.1f}s",
        flush=True,
    )
    summary = {
        "wave": 2,
        "n_configurations": n_tot,
        "pzc_mae_V": round(pzc_mae, 4),
        "pzc_r2": round(pzc_r2, 4),
        "baseline_pzc_mae_V": round(base_pzc_mae, 4),
        "capacitance_mae_uF_cm2": round(cap_mae, 3),
        "baseline_capacitance_mae_uF_cm2": round(base_cap_mae, 3),
        "curvature_a_mae_eV_V2": round(curv_mae, 5),
        "train_time_s": elapsed,
        "checkpoint": str(ckpt_path),
    }
    (sc_dir / "sc_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (REPO_ROOT / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running ChatDFT Wave 2 Science GPU Training Suite on device={device} ({gpu_name})", flush=True)
    t_start = time.perf_counter()
    gnn_rep = train_all_gnns(out_dir, device)
    gr_rep = train_hypothesis_grounder(out_dir, device)
    scf_rep = train_scf_predictor(out_dir, device)
    sc_rep = train_surface_charging_surrogate(out_dir, device)

    master = {
        "wave": 2,
        "device": device,
        "gpu_name": gpu_name,
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "total_wall_time_s": round(time.perf_counter() - t_start, 2),
        "gnn_surrogates": gnn_rep,
        "hypothesis_grounder": gr_rep,
        "scf_predictor": scf_rep,
        "sc_surrogate": sc_rep,
    }
    (out_dir / "science_models_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("\n=== ALL WAVE 2 SCIENCE GPU MODELS COMPLETED ===", flush=True)
    print(json.dumps(master, indent=2), flush=True)


if __name__ == "__main__":
    main()
