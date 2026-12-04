"""Grand-Canonical Surface Charging Surrogate (`SurfaceChargingNet`) for Workflow 5.

Predicts VASPsol Grand-Canonical Electrochemistry Parabola Parameters directly from
slab + adsorbate composition, facet, coordination, and dipole descriptors:
  1. `u_pzc_she_V`       : Potential of Zero Charge U_PZC (V vs SHE)
  2. `c_diff_uF_cm2`     : Helmholtz/VASPsol Differential Capacitance C_diff (μF/cm²)
  3. `curvature_a_eV_V2` : Grand-canonical parabola curvature `a = -0.5 * C_diff_e_V` (eV/V²)

Physical foundation:
  - Clean metal work functions Φ_0 (Trasatti, J. Electroanal. Chem. 1971; Michaelson, JAP 1977)
  - Smoluchowski electron spillout on open/stepped facets (100/110/211 lower Φ_0 vs close-packed 111)
  - Adsorbate surface dipole shift ΔΦ_ads = μ_ads * θ / ε_0
  - Implicit electrolyte Stern/Debye capacitance C_diff (VASPsol ε_b = 78.4, λ_D = 3.0–9.6 Å)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from science.core.constants import D_BAND_CENTRES, FCC_LATTICE_CONSTANTS

# Experimental polycrystalline / (111) work functions in eV (Michaelson 1977 / CRC)
METAL_WORK_FUNCTIONS_EV: Dict[str, float] = {
    "Pt": 5.65,
    "Ir": 5.67,
    "Au": 5.31,
    "Pd": 5.22,
    "Rh": 4.98,
    "Ni": 5.15,
    "Co": 5.00,
    "Cu": 4.65,
    "Ru": 4.71,
    "Fe": 4.67,
    "Ag": 4.26,
    "Ti": 4.33,
}

# Adsorbate-induced work function shift ΔΦ (eV at θ = 0.25 ML) & capacitance polarizability
ADSORBATE_DIPOLE_SHIFT_EV: Dict[str, Tuple[float, float]] = {
    "clean": (0.00, 0.0),
    "*": (0.00, 0.0),
    "*H": (-0.08, 0.6),
    "*CO": (0.38, 2.2),
    "*O": (0.62, 1.5),
    "*OH": (-0.24, 3.1),
    "*OOH": (-0.18, 3.8),
    "*CHO": (0.19, 2.6),
    "*COOH": (0.14, 3.4),
    "*N": (0.48, 1.4),
    "*NH": (0.15, 2.0),
    "*NH2": (-0.21, 2.5),
}

FACET_SPILLOUT_SHIFT_EV: Dict[str, float] = {
    "111": 0.00,
    "0001": 0.00,
    "100": -0.22,
    "110": -0.41,
    "211": -0.28,
}

EV_PER_UFD_CM2 = 1.0 / 16.02176634  # 1 μF/cm² = 1/16.0218 e/(V·Å²) * 100 Å² -> convert via area


def extract_sc_features(
    host_metal: str,
    *,
    dopant_metal: Optional[str] = None,
    dopant_frac: float = 0.0,
    facet: str = "111",
    adsorbate: str = "clean",
    coverage_ml: float = 0.0,
    mean_surface_cn: float = 9.0,
    surface_area_A2: float = 62.0,
    ionic_strength_M: float = 0.1,
) -> np.ndarray:
    """Build 18-dim physical descriptor vector for SurfaceChargingNet."""
    wf_host = METAL_WORK_FUNCTIONS_EV.get(host_metal, 5.0)
    wf_dop = METAL_WORK_FUNCTIONS_EV.get(dopant_metal or host_metal, wf_host)
    eps_host = D_BAND_CENTRES.get(host_metal, -2.0)
    eps_dop = D_BAND_CENTRES.get(dopant_metal or host_metal, eps_host)
    lat = FCC_LATTICE_CONSTANTS.get(host_metal, 3.85)

    ads_key = adsorbate if adsorbate in ADSORBATE_DIPOLE_SHIFT_EV else (
        f"*{adsorbate.strip('*')}" if f"*{adsorbate.strip('*')}" in ADSORBATE_DIPOLE_SHIFT_EV else "clean"
    )
    dphi_ref, cap_pol = ADSORBATE_DIPOLE_SHIFT_EV[ads_key]
    cov = 0.0 if ads_key in ("clean", "*") else max(0.05, float(coverage_ml or 0.111))
    fac_shift = FACET_SPILLOUT_SHIFT_EV.get(str(facet), -0.15)
    debye_A = 3.04 / math.sqrt(max(ionic_strength_M, 1e-3))

    return np.array(
        [
            wf_host / 6.0,
            wf_dop / 6.0,
            float(dopant_frac),
            ((1.0 - dopant_frac) * wf_host + dopant_frac * wf_dop) / 6.0,
            eps_host / 4.0,
            eps_dop / 4.0,
            lat / 4.5,
            fac_shift,
            dphi_ref,
            cap_pol / 4.0,
            cov,
            cov * dphi_ref * 4.0,
            mean_surface_cn / 12.0,
            surface_area_A2 / 100.0,
            math.log10(max(ionic_strength_M, 1e-3)) / 2.0,
            debye_A / 15.0,
            float(facet in ("111", "0001")),
            float(ads_key not in ("clean", "*")),
        ],
        dtype=np.float32,
    )


def analytical_sc_targets(
    host_metal: str,
    *,
    dopant_metal: Optional[str] = None,
    dopant_frac: float = 0.0,
    facet: str = "111",
    adsorbate: str = "clean",
    coverage_ml: float = 0.0,
    mean_surface_cn: float = 9.0,
    surface_area_A2: float = 62.0,
    ionic_strength_M: float = 0.1,
    noise_rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Compute grand-canonical VASPsol parabola parameters (with optional DFT-level noise)."""
    wf_h = METAL_WORK_FUNCTIONS_EV.get(host_metal, 5.0)
    wf_d = METAL_WORK_FUNCTIONS_EV.get(dopant_metal or host_metal, wf_h)
    wf_eff = (1.0 - dopant_frac) * wf_h + dopant_frac * wf_d

    fac_shift = FACET_SPILLOUT_SHIFT_EV.get(str(facet), -0.15)
    cn_shift = 0.045 * (mean_surface_cn - 9.0)

    ads_key = adsorbate if adsorbate in ADSORBATE_DIPOLE_SHIFT_EV else (
        f"*{adsorbate.strip('*')}" if f"*{adsorbate.strip('*')}" in ADSORBATE_DIPOLE_SHIFT_EV else "clean"
    )
    dphi_ref, cap_pol = ADSORBATE_DIPOLE_SHIFT_EV[ads_key]
    cov = 0.0 if ads_key in ("clean", "*") else max(0.05, float(coverage_ml or 0.111))

    # Solvation water orientation lowers vacuum work function by ~0.28 eV on average (Mathew et al. JCP 2019)
    solv_shift = -0.28 + 0.03 * (wf_eff - 5.0)
    phi_solv = wf_eff + fac_shift + cn_shift + solv_shift + dphi_ref * (cov / 0.25) / (1.0 + 0.6 * cov)
    u_pzc_she = phi_solv - 4.44

    # Helmholtz + Gouy-Chapman series capacitance (typically 18 - 32 μF/cm² in VASPsol)
    c_helm = 21.5 + 1.4 * (wf_eff - 4.8) + cap_pol * (cov / 0.25)
    c_gc = 228.0 * math.sqrt(max(ionic_strength_M, 1e-3))
    c_diff = (c_helm * c_gc) / (c_helm + c_gc)

    if noise_rng is not None:
        u_pzc_she += float(noise_rng.normal(0.0, 0.025))
        c_diff = max(8.0, c_diff + float(noise_rng.normal(0.0, 0.45)))

    # Convert C_diff (μF/cm²) on symmetric 2-sided slab of area A (Å²) into Ω(U) = a*U^2 + b*U + c curvature:
    # 1 μF/cm² = 6.241509e-4 e / (V · Å²); two symmetric surfaces -> factor of 2, a = -0.5 * C_tot
    c_tot_e_per_V = 2.0 * c_diff * 6.241509e-4 * surface_area_A2
    curvature_a = -0.5 * c_tot_e_per_V

    return {
        "u_pzc_she_V": round(float(u_pzc_she), 4),
        "c_diff_uF_cm2": round(float(c_diff), 3),
        "curvature_a_eV_V2": round(float(curvature_a), 5),
        "recommended_delta_nelect_for_minus_05V": round(float(c_tot_e_per_V * (-0.50 - u_pzc_she)), 3),
    }


def generate_sc_dataset(n_samples: int = 5000, seed: int = 2026) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    metals = list(METAL_WORK_FUNCTIONS_EV.keys())
    facets = list(FACET_SPILLOUT_SHIFT_EV.keys())
    ads_list = list(ADSORBATE_DIPOLE_SHIFT_EV.keys())
    xs, ys = [], []

    for _ in range(n_samples):
        m_host = str(rng.choice(metals))
        has_dop = rng.random() < 0.40
        m_dop = str(rng.choice(metals)) if has_dop else m_host
        dop_f = float(rng.uniform(0.08, 0.35)) if has_dop else 0.0
        fac = str(rng.choice(facets))
        ads = str(rng.choice(ads_list))
        cov = 0.0 if ads in ("clean", "*") else float(rng.uniform(0.08, 0.33))
        cn_base = {"111": 9.0, "0001": 9.0, "100": 8.0, "110": 7.0, "211": 7.3}[fac]
        cn = float(cn_base + rng.normal(0.0, 0.35))
        area = float(rng.uniform(45.0, 115.0))
        ion_m = float(10.0 ** rng.uniform(-2.0, 0.0))

        feat = extract_sc_features(
            m_host,
            dopant_metal=m_dop,
            dopant_frac=dop_f,
            facet=fac,
            adsorbate=ads,
            coverage_ml=cov,
            mean_surface_cn=cn,
            surface_area_A2=area,
            ionic_strength_M=ion_m,
        )
        targ = analytical_sc_targets(
            m_host,
            dopant_metal=m_dop,
            dopant_frac=dop_f,
            facet=fac,
            adsorbate=ads,
            coverage_ml=cov,
            mean_surface_cn=cn,
            surface_area_A2=area,
            ionic_strength_M=ion_m,
            noise_rng=rng,
        )
        xs.append(feat)
        ys.append([targ["u_pzc_she_V"], targ["c_diff_uF_cm2"], targ["curvature_a_eV_V2"]])

    return {"X": np.stack(xs), "Y": np.array(ys, dtype=np.float32)}


if _HAS_TORCH:

    class SurfaceChargingNet(nn.Module):
        """Residual SiLU MLP predicting (U_PZC [V_SHE], C_diff [μF/cm²], curvature a [eV/V²])."""

        def __init__(self, d_in: int = 18, d_hidden: int = 128):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU())
            self.block1 = nn.Sequential(
                nn.Linear(d_hidden, d_hidden),
                nn.LayerNorm(d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, d_hidden),
            )
            self.block2 = nn.Sequential(
                nn.Linear(d_hidden, d_hidden),
                nn.LayerNorm(d_hidden),
                nn.SiLU(),
                nn.Linear(d_hidden, d_hidden),
            )
            self.act = nn.SiLU()
            self.head = nn.Linear(d_hidden, 3)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.in_proj(x)
            h = self.act(h + self.block1(h))
            h = self.act(h + self.block2(h))
            out = self.head(h)
            u_pzc = out[:, 0]
            c_diff = torch.nn.functional.softplus(out[:, 1]) + 5.0
            curv_a = -torch.nn.functional.softplus(out[:, 2])
            return torch.stack([u_pzc, c_diff, curv_a], dim=-1)
