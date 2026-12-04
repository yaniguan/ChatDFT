"""Workflow 10A: Statistical Thermodynamics, CHE Free Energy Profiles, & Constant-Potential GC-DFT Pathways."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

from ase.thermochemistry import HarmonicThermo

from chatdft.storage import SurfaceChargingFit

CM1_TO_EV = 1.239841984e-4
KB_EV_PER_K = 8.617333262e-5


def compute_adsorbate_harmonic_thermo(
    energy_dft_eV: float,
    real_frequencies_cm1: Sequence[float],
    *,
    temperature_K: float = 298.15,
    low_freq_cutoff_cm1: float = 50.0,
) -> Dict[str, Any]:
    """Compute adsorbate or TS free energy G = E_DFT + ZPE + ∫Cv dT - T*S_vib with low-mode clamping.

    Clamping frustrated translations/rotations below `low_freq_cutoff_cm1` (default 50 cm⁻¹)
    prevents unphysical vibrational entropy divergence on catalyst surfaces.
    For a Transition State, pass ONLY the real modes (the 1 imaginary reaction mode is automatically excluded).
    """
    if not real_frequencies_cm1:
        return {
            "energy_dft_eV": round(float(energy_dft_eV), 6),
            "zpe_eV": 0.0,
            "internal_thermal_eV": 0.0,
            "ts_vib_eV": 0.0,
            "free_energy_eV": round(float(energy_dft_eV), 6),
            "n_modes": 0,
        }

    clamped_eV = [max(float(w), float(low_freq_cutoff_cm1)) * CM1_TO_EV for w in real_frequencies_cm1 if w > 0]
    ht = HarmonicThermo(vib_energies=clamped_eV, potentialenergy=float(energy_dft_eV))
    zpe = float(ht.get_ZPE_correction())
    u_tot = float(ht.get_internal_energy(temperature=temperature_K, verbose=False))
    s_vib = float(ht.get_entropy(temperature=temperature_K, verbose=False))
    f_helm = float(ht.get_helmholtz_energy(temperature=temperature_K, verbose=False))

    return {
        "energy_dft_eV": round(float(energy_dft_eV), 6),
        "zpe_eV": round(zpe, 6),
        "internal_thermal_eV": round(u_tot - float(energy_dft_eV) - zpe, 6),
        "ts_vib_eV": round(temperature_K * s_vib, 6),
        "free_energy_eV": round(f_helm, 6),
        "n_modes": len(clamped_eV),
        "low_freq_cutoff_cm1": low_freq_cutoff_cm1,
    }


def evaluate_che_pathway(
    states: Sequence[Dict[str, Any]],
    *,
    u_rhe_V: float = 0.0,
    ph: float = 0.0,
    scale: str = "RHE",  # "RHE" or "SHE"
    temperature_K: float = 298.15,
    equilibrium_potential_V: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate a multi-step Computational Hydrogen Electrode (CHE) free energy & barrier diagram.

    Each entry in `states` specifies:
      - `label`: state name (e.g. `"* + CO2"`, `"*COOH"`, `"*CO + H2O"`, `"* + CO"`)
      - `g0_eV`: relative (or absolute) free energy at U = 0 V vs RHE
      - `n_electrons`: cumulative electrons transferred relative to initial state (e.g. `0, -1, -2, -2` for reduction)
      - `barrier_eV`: optional activation barrier ΔG‡ from this state to the next state
      - `beta`: optional symmetry/transfer factor β ∈ [0, 1] for barrier shift with potential (default 0.5)
    """
    if len(states) < 2:
        raise ValueError("Reaction pathway requires at least 2 states.")

    kbt_ln10 = KB_EV_PER_K * temperature_K * math.log(10.0)
    # Convert applied potential into effective RHE driving potential
    eff_u_rhe = float(u_rhe_V) if scale.upper() == "RHE" else float(u_rhe_V) + kbt_ln10 * float(ph)

    g_base = float(states[0]["g0_eV"])
    shifted_g: List[float] = []
    labels: List[str] = []

    for st in states:
        labels.append(str(st["label"]))
        rel_g0 = float(st["g0_eV"]) - g_base
        # Convention: n_pcet = number of (H+ + e-) consumed up to this intermediate.
        # In reduction: consuming k (H+ + e-) shifts G by -k * e * U_RHE (stabilized at negative U_RHE, destabilized at positive U_RHE -> wait:
        # Reactant state has k fewer electrons on surface? Wait: H+ + e- + * -> *H:
        # μ(H+ + e-) = 0.5 G(H2) - e * U_RHE.
        # Therefore ΔG(* + (H+ + e-) -> *H) = ΔG_0 - (-e * U_RHE) = ΔG_0 + e * U_RHE!
        # Let's support signed `che_slope` (= +1 per H+ + e- consumed in reduction, -1 per H+ + e- released in oxidation):
        # Or `n_protons_consumed`: ΔG(U_RHE) = ΔG(0) + n_protons_consumed * U_RHE!
        n_h_consumed = float(st.get("n_h_consumed", -float(st.get("n_electrons", 0.0))))
        g_u = rel_g0 + n_h_consumed * eff_u_rhe
        shifted_g.append(round(g_u, 5))

    step_dgs: List[Dict[str, Any]] = []
    max_dg = -1e9
    pds_idx = 0
    for i in range(len(states) - 1):
        dg = round(shifted_g[i + 1] - shifted_g[i], 5)
        raw_bar = states[i].get("barrier_eV")
        bar_u = None
        if raw_bar is not None:
            beta = float(states[i].get("beta", 0.5))
            # Brønsted-Evans-Polanyi / Butler-Volmer shift relative to U=0 step ΔG
            dg0 = (float(states[i + 1]["g0_eV"]) - float(states[i]["g0_eV"]))
            bar_u = round(max(0.0, dg, float(raw_bar) + beta * (dg - dg0)), 5)
        if dg > max_dg:
            max_dg = dg
            pds_idx = i
        step_dgs.append(
            {
                "step_index": i + 1,
                "transition": f"{labels[i]} -> {labels[i + 1]}",
                "delta_G_eV": dg,
                "barrier_eV": bar_u,
            }
        )

    # Compute U_L (at U=0) from elementary PCET steps
    pcet_u_limits: List[float] = []
    for i in range(len(states) - 1):
        nh_i = float(states[i].get("n_h_consumed", -float(states[i].get("n_electrons", 0.0))))
        nh_j = float(states[i + 1].get("n_h_consumed", -float(states[i + 1].get("n_electrons", 0.0))))
        d_nh = nh_j - nh_i
        dg0 = float(states[i + 1]["g0_eV"]) - float(states[i]["g0_eV"])
        if abs(d_nh) > 1e-6:
            # At limiting potential U_L: dg0 + d_nh * U_L = 0 => U_L = -dg0 / d_nh
            pcet_u_limits.append(-dg0 / d_nh)

    # For reduction (d_nh > 0), most negative U_L is limiting; for oxidation (d_nh < 0), most positive U_L is limiting
    u_limiting = None
    overpotential = None
    if pcet_u_limits:
        avg_dnh = float(states[-1].get("n_h_consumed", 0.0)) - float(states[0].get("n_h_consumed", 0.0))
        if avg_dnh >= 0:
            u_limiting = round(min(pcet_u_limits), 4)
            overpotential = round(abs(equilibrium_potential_V - u_limiting), 4)
        else:
            u_limiting = round(max(pcet_u_limits), 4)
            overpotential = round(abs(u_limiting - equilibrium_potential_V), 4)

    return {
        "u_rhe_V": round(eff_u_rhe, 4),
        "ph": ph,
        "labels": labels,
        "free_energies_eV": shifted_g,
        "steps": step_dgs,
        "pds_step": step_dgs[pds_idx]["transition"],
        "max_step_delta_G_eV": round(max_dg, 4),
        "limiting_potential_V": u_limiting,
        "overpotential_V": overpotential,
    }


def evaluate_gcdft_pathway(
    pathway_specs: Sequence[Dict[str, Any]],
    fits_by_id: Dict[str, SurfaceChargingFit],
    *,
    u_V: float = 0.0,
    scale: str = "RHE",
    ph: float = 13.0,
) -> Dict[str, Any]:
    """Evaluate a constant-potential reaction profile directly from fitted `SurfaceChargingFit` parabolas.

    Each item in `pathway_specs`:
      `{"label": "*CO", "sc_group_id": "sc_Pt_CO", "gas_offset_eV": 0.0, "thermo_corr_eV": 0.18, "n_h_consumed": 2}`
    """
    energies: List[float] = []
    labels: List[str] = []
    for sp in pathway_specs:
        labels.append(str(sp["label"]))
        fit = fits_by_id[sp["sc_group_id"]]
        g_surf = fit.eval_g_rhe(u_V, ph=ph) if scale.upper() == "RHE" else fit.eval_g_she(u_V)
        g_tot = (
            g_surf
            + float(sp.get("gas_offset_eV", 0.0))
            + float(sp.get("thermo_corr_eV", 0.0))
            + float(sp.get("n_h_consumed", 0.0)) * (u_V if scale.upper() == "RHE" else (u_V + 0.059159 * ph))
        )
        energies.append(g_tot)

    g0 = energies[0] if energies else 0.0
    rel = [round(e - g0, 5) for e in energies]
    return {
        "potential_V": u_V,
        "scale": scale.upper(),
        "ph": ph,
        "labels": labels,
        "relative_grand_free_energies_eV": rel,
    }
