"""Neural + Spectral FFT SCF Convergence & Remaining-Step Predictor."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

SCF_CLASSES = ["healthy", "charge_sloshing", "slow_monotonic", "magnetic_instability", "diverging"]


def extract_scf_sequence_and_fft(
    energy_diffs: Sequence[float],
    seq_len: int = 32,
    target_ediff: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw |ΔE_n| trajectory into padded 2-channel sequence + 12-dim spectral/statistical vector."""
    arr = np.abs(np.asarray(energy_diffs, dtype=np.float64))
    log_e = np.log10(np.clip(arr, 1e-18, 1e4)).astype(np.float32)
    diffs = np.diff(log_e, prepend=log_e[0]).astype(np.float32)

    seq = np.zeros((2, seq_len), dtype=np.float32)
    take = min(len(log_e), seq_len)
    if take > 0:
        seq[0, -take:] = log_e[-take:] / 6.0  # Normalize around [-3, +1]
        seq[1, -take:] = diffs[-take:]

    # Spectral & statistical features (skip step 1 if it is VASP's initial -E_tot jump)
    n = len(log_e)
    tail_e = log_e[1:] if (n >= 5 and (log_e[0] - log_e[1]) > 1.0) else log_e
    nt = len(tail_e)
    if nt >= 4:
        x = np.arange(nt, dtype=np.float32)
        slope, intercept = np.polyfit(x, tail_e, 1)
        detrended = tail_e - (slope * x + intercept)
        fft_mag = np.abs(np.fft.rfft(detrended * np.hanning(nt)))
        tot_p = float(np.sum(fft_mag**2)) + 1e-12
        ac_ratio = float(np.sum(fft_mag[1:] ** 2) / tot_p)
        dom_freq = float(np.argmax(fft_mag[1:]) + 1) / max(nt, 1) if len(fft_mag) > 1 else 0.0
        sign_chg = float(np.mean(np.abs(np.diff(np.sign(detrended))) > 0))
    else:
        slope, intercept, ac_ratio, dom_freq, sign_chg = -0.2, 0.0, 0.0, 0.0, 0.0

    log_target = math.log10(max(target_ediff, 1e-12))
    gap_to_target = float(log_e[-1] - log_target) if n > 0 else 5.0
    stats = np.array(
        [
            float(n) / 60.0,
            float(log_e[0]) / 6.0 if n > 0 else 0.0,
            float(log_e[-1]) / 6.0 if n > 0 else 0.0,
            float(slope),
            float(intercept) / 6.0,
            ac_ratio,
            dom_freq,
            sign_chg,
            gap_to_target / 6.0,
            float(np.std(diffs)) if n > 1 else 0.0,
            float(np.max(diffs)) if n > 1 else 0.0,
            log_target / 6.0,
        ],
        dtype=np.float32,
    )
    return seq, stats


def generate_synthetic_scf_dataset(
    n_samples: int = 4000,
    prefix_steps: int = 20,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Synthesize realistic metallic/oxide/adsorbate VASP SCF trajectories across 5 physical regimes."""
    rng = np.random.default_rng(seed)
    seqs, stats_list, cls_labels, rem_steps = [], [], [], []
    target_ediff = 1e-5
    log_target = -5.0

    for i in range(n_samples):
        cls_id = i % 5
        full_len = 120
        t = np.arange(full_len, dtype=np.float64)
        log_init = rng.uniform(-0.3, 0.8)

        if cls_id == 0:  # Healthy fast Davidson/CG convergence (18 - 48 total steps)
            rate = rng.uniform(0.13, 0.28)
            curve = log_init - rate * t + rng.normal(0.0, 0.06, size=full_len)
        elif cls_id == 1:  # Metallic slab Kerker charge sloshing (high AC oscillation)
            rate = rng.uniform(0.015, 0.06)
            amp = rng.uniform(0.45, 1.15)
            freq = rng.uniform(0.22, 0.45) * 2.0 * math.pi
            curve = log_init - rate * t + amp * np.sin(freq * t) + rng.normal(0.0, 0.05, size=full_len)
        elif cls_id == 2:  # Slow monotonic convergence (65 - 115 steps)
            rate = rng.uniform(0.045, 0.082)
            curve = log_init - rate * t + rng.normal(0.0, 0.03, size=full_len)
        elif cls_id == 3:  # Magnetic spin-state flip / sudden jump mid-SCF
            rate = rng.uniform(0.09, 0.16)
            jump_at = int(rng.integers(8, 17))
            jump = np.where(t >= jump_at, rng.uniform(0.9, 1.8) * np.exp(-0.18 * np.maximum(0, t - jump_at)), 0.0)
            curve = log_init - rate * t + jump + rng.normal(0.0, 0.05, size=full_len)
        else:  # Diverging SCF
            rate = rng.uniform(-0.08, -0.01)
            curve = log_init - rate * t + 0.25 * np.sin(1.7 * t) + rng.normal(0.0, 0.08, size=full_len)

        hit_indices = np.where(curve <= log_target)[0]
        total_to_conv = float(hit_indices[0] + 1) if len(hit_indices) > 0 else 120.0

        obs_len = int(rng.integers(10, prefix_steps + 1))
        obs_ediffs = 10.0 ** curve[:obs_len]
        rem = max(0.0, total_to_conv - obs_len)

        s_mat, st_vec = extract_scf_sequence_and_fft(obs_ediffs, seq_len=32, target_ediff=target_ediff)
        seqs.append(s_mat)
        stats_list.append(st_vec)
        cls_labels.append(cls_id)
        rem_steps.append(rem)

    return {
        "seq": np.stack(seqs),
        "stats": np.stack(stats_list),
        "cls": np.array(cls_labels, dtype=np.int64),
        "rem_steps": np.array(rem_steps, dtype=np.float32),
    }


if _HAS_TORCH:

    class SCFTrajectoryNet(nn.Module):
        """Dual-head 1D-Conv + BiGRU + Spectral MLP for SCF sloshing diagnosis & step prediction."""

        def __init__(self, d_hidden: int = 64, n_classes: int = 5):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(2, 32, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(32, d_hidden, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            self.gru = nn.GRU(d_hidden, d_hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.stats_mlp = nn.Sequential(
                nn.Linear(12, d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, d_hidden),
                nn.SiLU(),
            )
            self.cls_head = nn.Sequential(
                nn.Linear(2 * d_hidden, d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, n_classes),
            )
            self.step_head = nn.Sequential(
                nn.Linear(2 * d_hidden, d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, 1),
            )

        def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # seq: (B, 2, L), stats: (B, 12)
            c_feat = self.conv(seq).transpose(1, 2)  # (B, L, d_hidden)
            g_out, _ = self.gru(c_feat)
            seq_emb = g_out[:, -1, :]
            st_emb = self.stats_mlp(stats)
            joint = torch.cat([seq_emb, st_emb], dim=-1)
            logits = self.cls_head(joint)
            steps_pred = F.softplus(self.step_head(joint)).squeeze(-1)
            return logits, steps_pred


def predict_scf_with_checkpoint(
    energy_diffs: Sequence[float],
    checkpoint_path: Path | str,
    target_ediff: float = 1e-5,
    device: str = "cpu",
) -> Dict[str, Any]:
    if not _HAS_TORCH:
        raise ImportError("PyTorch required for neural SCF prediction")
    payload = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    net = SCFTrajectoryNet(d_hidden=int(payload.get("d_hidden", 64)))
    net.load_state_dict(payload["state_dict"])
    net.to(device)
    net.eval()

    seq, stats = extract_scf_sequence_and_fft(energy_diffs, seq_len=32, target_ediff=target_ediff)
    with torch.no_grad():
        s_t = torch.from_numpy(seq).unsqueeze(0).to(device)
        st_t = torch.from_numpy(stats).unsqueeze(0).to(device)
        logits, rem = net(s_t, st_t)
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        pred_cls = int(np.argmax(probs))
        rem_val = float(rem[0].cpu().item())

    return {
        "diagnosis": SCF_CLASSES[pred_cls],
        "confidence": round(float(probs[pred_cls]), 4),
        "estimated_remaining_steps": round(rem_val, 1),
        "probabilities": {SCF_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(SCF_CLASSES))},
    }
