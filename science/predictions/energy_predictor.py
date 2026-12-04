"""CUDA-Accelerated Surface Adsorption Energy GNN Trainer, Benchmark & Uncertainty Ensemble."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from science.core.constants import (
    ADSORBATE_OFFSETS,
    CN_BINDING_SLOPE,
    D_BAND_CENTRES,
    D_BAND_COUPLING,
    FCC_LATTICE_CONSTANTS,
)
from science.predictions.gnn_models import GraphData, _check_torch, build_model
from science.representations.surface_graph import SurfaceTopologyGraph

ADSORBATE_VOCAB = ["*H", "*O", "*OH", "*OOH", "*CO", "*CHO", "*COOH", "*N", "*NH", "*NH2"]
EXTENDED_ADS_OFFSETS: Dict[str, float] = {
    **ADSORBATE_OFFSETS,
    "*OOH": -1.10,
    "*CHO": -1.55,
    "*COOH": -1.75,
    "*N": -3.85,
    "*NH": -2.60,
    "*NH2": -1.65,
}


def _generate_slab(
    element: str,
    n_atoms: int = 12,
    rng: Optional[np.random.Generator] = None,
    defect_prob: float = 0.25,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    if rng is None:
        rng = np.random.default_rng()
    a = FCC_LATTICE_CONSTANTS.get(element, 3.85) * (1.0 + rng.normal(0.0, 0.015))
    d = a / math.sqrt(2.0)

    n_per_layer = max(n_atoms // 2, 4)
    nx_atoms = int(math.ceil(math.sqrt(n_per_layer)))
    ny_atoms = int(math.ceil(n_per_layer / nx_atoms))

    positions: List[List[float]] = []
    for layer in range(2):
        z = 10.0 + layer * d * math.sqrt(2.0 / 3.0)
        offset = 0.5 * d * layer
        for ix in range(nx_atoms):
            for iy in range(ny_atoms):
                if len(positions) >= n_atoms:
                    break
                x = ix * d + offset + rng.normal(0.0, 0.025)
                y = iy * d * math.sqrt(3.0) / 2.0 + rng.normal(0.0, 0.025)
                positions.append([x, y, z])

    # Optional surface step/vacancy under-coordination defect
    if len(positions) > 6 and rng.random() < defect_prob:
        positions.pop()

    pos_arr = np.array(positions, dtype=np.float64)
    elems = [element] * len(pos_arr)
    cell = np.array(
        [[nx_atoms * d, 0.0, 0.0], [0.5 * d, ny_atoms * d * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 25.0]],
        dtype=np.float64,
    )
    return pos_arr, elems, cell


def synthetic_adsorption_energy(
    element: str,
    adsorbate: str = "*OH",
    cn: float = 9.0,
    min_dist_A: float = 2.75,
    noise_std: float = 0.04,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Physically grounded d-band + generalized coordination + strain adsorption energy generator."""
    if rng is None:
        rng = np.random.default_rng()
    eps_d = D_BAND_CENTRES.get(element, -2.0)
    ads_off = EXTENDED_ADS_OFFSETS.get(adsorbate, -1.2)
    a_eq = FCC_LATTICE_CONSTANTS.get(element, 3.85) / math.sqrt(2.0)
    strain = (min_dist_A - a_eq) / max(a_eq, 1.0)
    # Upshifted d-band center (less negative eps_d, closer to E_F) strengthens adsorption (Hammer & Norskov, 2000)
    e_ads = -D_BAND_COUPLING * (eps_d + 4.5) + ads_off + CN_BINDING_SLOPE * (cn - 9.0) - 2.2 * strain
    e_ads += rng.normal(0.0, noise_std)
    return float(e_ads)


@dataclass
class AdsorptionSample:
    element: str
    adsorbate: str
    positions: np.ndarray
    elements: List[str]
    cell: np.ndarray
    energy: float
    cn_mean: float


def _adsorbate_one_hot(adsorbate: str) -> np.ndarray:
    vec = np.zeros(len(ADSORBATE_VOCAB), dtype=np.float32)
    clean = adsorbate if adsorbate.startswith("*") else f"*{adsorbate.rstrip('*')}"
    if clean in ADSORBATE_VOCAB:
        vec[ADSORBATE_VOCAB.index(clean)] = 1.0
    return vec


def build_enriched_graph(
    positions: np.ndarray,
    elements: Sequence[str],
    cell: np.ndarray,
    adsorbate: str = "*CO",
    y: Optional[float] = None,
) -> GraphData:
    """Build Voronoi SurfaceTopologyGraph conditioned on adsorbate identity (d_node = 6 + 10 = 16)."""
    stg = SurfaceTopologyGraph(positions, list(elements), cell)
    stg.build()
    x_surf = stg.node_feature_matrix()  # (N, 6)
    ads_oh = np.broadcast_to(_adsorbate_one_hot(adsorbate), (x_surf.shape[0], len(ADSORBATE_VOCAB)))
    x_full = np.concatenate([x_surf, ads_oh], axis=-1).astype(np.float32)
    ei, ea = stg.edge_index_and_attr()
    return GraphData.from_numpy(x_full, ei, ea, positions, y=y, batch_idx=0)


def generate_dataset(
    n_samples: int = 1200,
    elements: Optional[List[str]] = None,
    adsorbates: Optional[List[str]] = None,
    seed: int = 42,
    n_atoms: int = 12,
    dopant_prob: float = 0.35,
) -> List[AdsorptionSample]:
    rng = np.random.default_rng(seed)
    elems_pool = elements or list(D_BAND_CENTRES.keys())
    ads_pool = adsorbates or ADSORBATE_VOCAB
    samples: List[AdsorptionSample] = []

    for _ in range(n_samples):
        elem = str(rng.choice(elems_pool))
        ads = str(rng.choice(ads_pool))
        pos, el_list, cell = _generate_slab(elem, n_atoms=n_atoms, rng=rng)
        dop_frac = 0.0
        dop_elem = elem
        if len(el_list) >= 6 and rng.random() < dopant_prob:
            dop_elem = str(rng.choice(elems_pool))
            n_dop = int(rng.integers(1, max(2, len(el_list) // 4 + 1)))
            dop_idx = rng.choice(len(el_list), size=n_dop, replace=False)
            for di in dop_idx:
                el_list[int(di)] = dop_elem
            dop_frac = float(n_dop) / float(len(el_list))

        stg = SurfaceTopologyGraph(pos, el_list, cell)
        stg.build()
        cn_vals = [n.coordination for n in stg.nodes]
        cn_mean = float(np.mean(cn_vals)) if cn_vals else 9.0
        dists = [e.length for e in stg.edges] if stg.edges else [2.75]
        e_host = synthetic_adsorption_energy(elem, ads, cn_mean, min_dist_A=float(np.min(dists)), noise_std=0.0, rng=rng)
        e_dop = synthetic_adsorption_energy(dop_elem, ads, cn_mean, min_dist_A=float(np.min(dists)), noise_std=0.0, rng=rng)
        e_val = float((1.0 - dop_frac) * e_host + dop_frac * e_dop + rng.normal(0.0, 0.04))
        samples.append(
            AdsorptionSample(
                element=elem if dop_frac == 0.0 else f"{dop_elem}@{elem}",
                adsorbate=ads,
                positions=pos,
                elements=el_list,
                cell=cell,
                energy=e_val,
                cn_mean=cn_mean,
            )
        )
    return samples


def samples_to_graphs(samples: Sequence[AdsorptionSample]) -> List[GraphData]:
    _check_torch()
    return [build_enriched_graph(s.positions, s.elements, s.cell, s.adsorbate, y=s.energy) for s in samples]


def collate_graphs(graphs: Sequence[GraphData], device: Optional["torch.device | str"] = None) -> GraphData:
    xs, eis, eas, poss, batches, ys = [], [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        n = g.x.shape[0]
        xs.append(g.x)
        eis.append(g.edge_index + offset)
        eas.append(g.edge_attr)
        poss.append(g.pos)
        batches.append(torch.full((n,), i, dtype=torch.long, device=g.x.device))
        if g.y is not None:
            ys.append(g.y)
        offset += n

    batched = GraphData(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(eis, dim=1),
        edge_attr=torch.cat(eas, dim=0),
        pos=torch.cat(poss, dim=0),
        batch=torch.cat(batches, dim=0),
        y=torch.cat(ys, dim=0) if ys else None,
    )
    return batched.to(device) if device is not None else batched


@dataclass
class TrainResult:
    model_name: str
    train_mae: float
    val_mae: float
    test_mae: float
    test_rmse: float
    test_r2: float
    train_time_s: float
    n_params: int
    device: str = "cpu"
    checkpoint_path: str = ""
    loss_curve: List[float] = field(default_factory=list)


def _evaluate_metrics(
    model: nn.Module,
    graphs: Sequence[GraphData],
    batch_size: int = 32,
    device: "torch.device | str" = "cpu",
) -> Tuple[float, float, float]:
    model.eval()
    preds_all: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch = collate_graphs(graphs[start : start + batch_size], device=device)
            pred = model(batch)
            preds_all.append(pred.detach().cpu().numpy())
            ys_all.append(batch.y.detach().cpu().numpy())
    p_arr = np.concatenate(preds_all)
    y_arr = np.concatenate(ys_all)
    mae = float(np.mean(np.abs(p_arr - y_arr)))
    rmse = float(np.sqrt(np.mean((p_arr - y_arr) ** 2)))
    ss_res = float(np.sum((y_arr - p_arr) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2)) or 1e-12
    r2 = float(1.0 - ss_res / ss_tot)
    return mae, rmse, r2


def train_and_evaluate(
    model_name: str,
    train_graphs: Sequence[GraphData],
    val_graphs: Sequence[GraphData],
    test_graphs: Sequence[GraphData],
    *,
    n_epochs: int = 150,
    lr: float = 1.5e-3,
    batch_size: int = 32,
    device: Optional[str] = None,
    save_path: Optional[Path | str] = None,
    seed: int = 42,
    **model_kwargs: Any,
) -> Tuple[nn.Module, TrainResult]:
    """Train a GNN architecture on CUDA GPU (with best-val checkpointing) and evaluate MAE/RMSE/R²."""
    _check_torch()
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    d_node = int(train_graphs[0].x.shape[1])
    model_kwargs.setdefault("d_node", d_node)
    model = build_model(model_name, **model_kwargs).to(dev)

    # Pre-stage dataset graphs onto target GPU memory so training has zero PCIe bottleneck
    tr_gpu = [g.to(dev) for g in train_graphs]
    va_gpu = [g.to(dev) for g in val_graphs]
    te_gpu = [g.to(dev) for g in test_graphs]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

    loss_curve: List[float] = []
    best_val_mae = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(tr_gpu)).tolist()
        ep_loss = 0.0
        n_b = 0
        for start in range(0, len(tr_gpu), batch_size):
            batch = collate_graphs([tr_gpu[i] for i in perm[start : start + batch_size]])
            pred = model(batch)
            loss = F.smooth_l1_loss(pred, batch.y, beta=0.08)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        loss_curve.append(round(ep_loss / max(n_b, 1), 6))

        if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
            val_mae, _, _ = _evaluate_metrics(model, va_gpu, batch_size=batch_size, device=dev)
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(dev)

    elapsed = time.perf_counter() - t0
    tr_mae, _, _ = _evaluate_metrics(model, tr_gpu, batch_size=batch_size, device=dev)
    va_mae, _, _ = _evaluate_metrics(model, va_gpu, batch_size=batch_size, device=dev)
    te_mae, te_rmse, te_r2 = _evaluate_metrics(model, te_gpu, batch_size=batch_size, device=dev)

    ckpt_str = ""
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "model_kwargs": model_kwargs,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "adsorbate_vocab": ADSORBATE_VOCAB,
                "metrics": {"val_mae": va_mae, "test_mae": te_mae, "test_rmse": te_rmse, "test_r2": te_r2},
            },
            p,
        )
        ckpt_str = str(p)

    res = TrainResult(
        model_name=model_name,
        train_mae=round(tr_mae, 5),
        val_mae=round(va_mae, 5),
        test_mae=round(te_mae, 5),
        test_rmse=round(te_rmse, 5),
        test_r2=round(te_r2, 5),
        train_time_s=round(elapsed, 2),
        n_params=int(sum(p.numel() for p in model.parameters())),
        device=str(dev),
        checkpoint_path=ckpt_str,
        loss_curve=loss_curve,
    )
    return model, res


def load_trained_gnn(checkpoint_path: Path | str, device: str = "cpu") -> nn.Module:
    _check_torch()
    payload = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = build_model(payload["model_name"], **payload["model_kwargs"])
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


def predict_adsorption_ensemble(
    positions: np.ndarray,
    elements: Sequence[str],
    cell: np.ndarray,
    adsorbate: str,
    checkpoint_paths: Sequence[Path | str],
    device: str = "cpu",
) -> Dict[str, float]:
    """Predict E_ads ± uncertainty using trained GNN ensemble checkpoints."""
    _check_torch()
    g = build_enriched_graph(positions, elements, cell, adsorbate=adsorbate).to(device)
    preds: List[float] = []
    with torch.no_grad():
        for cp in checkpoint_paths:
            model = load_trained_gnn(cp, device=device)
            preds.append(float(model(g).squeeze().item()))
    arr = np.array(preds, dtype=float)
    mean_v = round(float(arr.mean()), 4)
    std_v = round(float(arr.std()), 4)
    return {
        "adsorbate": adsorbate,
        "mean_eV": mean_v,
        "std_eV": std_v,
        "e_ads_mean_eV": mean_v,
        "e_ads_std_eV": std_v,
        "ensemble_size": len(preds),
        "n_models": len(preds),
        "member_predictions_eV": [round(float(p), 4) for p in preds],
    }


def evaluate_ensemble_metrics(
    checkpoint_paths: Sequence[Path | str],
    test_graphs: Sequence[GraphData],
    batch_size: int = 32,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate true ensemble-averaged prediction & calibrated uncertainty on a held-out test set."""
    _check_torch()
    models = [load_trained_gnn(cp, device=device) for cp in checkpoint_paths]
    te_gpu = [g.to(device) for g in test_graphs]
    member_preds: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []

    with torch.no_grad():
        for m_idx, model in enumerate(models):
            preds_m: List[np.ndarray] = []
            for start in range(0, len(te_gpu), batch_size):
                batch = collate_graphs(te_gpu[start : start + batch_size])
                preds_m.append(model(batch).detach().cpu().numpy())
                if m_idx == 0:
                    ys_all.append(batch.y.detach().cpu().numpy())
            member_preds.append(np.concatenate(preds_m))

    stack = np.stack(member_preds, axis=0)  # (M, N_test)
    ens_mean = stack.mean(axis=0)
    ens_std = np.sqrt(stack.var(axis=0) + 0.04**2)  # Epistemic + aleatoric (0.04 eV) quadrature
    y_true = np.concatenate(ys_all)

    mae = float(np.mean(np.abs(ens_mean - y_true)))
    rmse = float(np.sqrt(np.mean((ens_mean - y_true) ** 2)))
    ss_res = float(np.sum((y_true - ens_mean) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) or 1e-12
    r2 = float(1.0 - ss_res / ss_tot)
    cov_90 = float(np.mean(np.abs(ens_mean - y_true) <= 1.645 * ens_std))
    return {
        "ensemble_size": len(models),
        "ensemble_test_mae_eV": round(mae, 5),
        "ensemble_test_rmse_eV": round(rmse, 5),
        "ensemble_test_r2": round(r2, 5),
        "calibrated_90pct_coverage": round(cov_90, 4),
    }
