"""Workflow 10B: Stiff Surface Microkinetic Solver (`solve_ivp` BDF + Steady-State + Degree of Rate Control)."""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

KB_EV_PER_K = 8.617333262e-5
PLANCK_EV_S = 4.135667696e-15


def eyring_rate_constant(barrier_eV: float, temperature_K: float) -> float:
    kbt = KB_EV_PER_K * max(temperature_K, 1.0)
    pref = kbt / PLANCK_EV_S
    exponent = max(-200.0, min(50.0, -float(barrier_eV) / kbt))
    return float(pref * math.exp(exponent))


def solve_microkinetic_network(
    elementary_steps: Sequence[Dict[str, Any]],
    *,
    species_names: Sequence[str],
    temperature_K: float = 298.15,
    pressures_bar: Dict[str, float] | None = None,
    t_max_s: float = 1e4,
) -> Dict[str, Any]:
    """Solve stiff mean-field surface microkinetic ODEs to steady state and compute TOF + Campbell X_RC.

    Conventions:
      - `species_names`: adsorbed species list `["*A", "*B", ...]`; free site `"*"` coverage is `1 - sum(θ)`.
      - Each step in `elementary_steps`:
          `{
             "name": "A_ads",
             "reactants": ["*"],          # adsorbed species or "*"
             "gas_reactants": {"A_g": 1}, # optional gas partial pressures in bar
             "products": ["*A"],
             "gas_products": {},
             "ga_fwd_eV": 0.45,           # forward activation free energy ΔG‡_fwd
             "dg_rxn_eV": -0.30,          # elementary reaction free energy ΔG_rxn
           }`
    """
    p_map = dict(pressures_bar or {})
    n_sp = len(species_names)
    sp_idx = {name: i for i, name in enumerate(species_names)}

    def _compute_rates(theta: np.ndarray, ga_shifts: np.ndarray | None = None) -> np.ndarray:
        th_clipped = np.clip(theta, 0.0, 1.0)
        theta_free = max(0.0, 1.0 - float(np.sum(th_clipped)))
        rates = np.zeros(len(elementary_steps), dtype=float)

        for s_i, st in enumerate(elementary_steps):
            shift = float(ga_shifts[s_i]) if ga_shifts is not None else 0.0
            ga_f = max(0.0, float(st["ga_fwd_eV"]) + shift)
            dg = float(st["dg_rxn_eV"])
            ga_r = max(0.0, ga_f - dg)  # Thermodynamic consistency: k_f / k_r = exp(-ΔG / kBT)!

            kf = eyring_rate_constant(ga_f, temperature_K)
            kr = eyring_rate_constant(ga_r, temperature_K)

            rf = kf
            for r in st.get("reactants", []):
                rf *= theta_free if r == "*" else th_clipped[sp_idx[r]]
            for g_name, nu in (st.get("gas_reactants") or {}).items():
                rf *= float(p_map.get(g_name, 1.0)) ** float(nu)

            rr = kr
            for p in st.get("products", []):
                rr *= theta_free if p == "*" else th_clipped[sp_idx[p]]
            for g_name, nu in (st.get("gas_products") or {}).items():
                rr *= float(p_map.get(g_name, 1.0)) ** float(nu)

            rates[s_i] = rf - rr
        return rates

    def _rhs(_t: float, theta: np.ndarray, ga_shifts: np.ndarray | None = None) -> np.ndarray:
        rates = _compute_rates(theta, ga_shifts=ga_shifts)
        dtheta = np.zeros(n_sp, dtype=float)
        for s_i, st in enumerate(elementary_steps):
            net = rates[s_i]
            for r in st.get("reactants", []):
                if r in sp_idx:
                    dtheta[sp_idx[r]] -= net
            for p in st.get("products", []):
                if p in sp_idx:
                    dtheta[sp_idx[p]] += net
        return dtheta

    def _steady_state(ga_shifts: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
        y0 = np.zeros(n_sp, dtype=float)
        sol = solve_ivp(
            lambda t, y: _rhs(t, y, ga_shifts),
            t_span=(0.0, t_max_s),
            y0=y0,
            method="BDF",
            rtol=1e-7,
            atol=1e-11,
        )
        y_ss = np.clip(sol.y[:, -1], 0.0, 1.0)
        # Polish steady state via Newton root finder
        polished = root(lambda y: _rhs(0.0, y, ga_shifts), y_ss, method="hybr")
        if polished.success and np.all(polished.x >= -1e-5) and np.sum(polished.x) <= 1.0 + 1e-4:
            y_ss = np.clip(polished.x, 0.0, 1.0)
        if np.sum(y_ss) > 1.0:
            y_ss /= np.sum(y_ss)
        return y_ss, _compute_rates(y_ss, ga_shifts=ga_shifts)

    theta_ss, net_rates = _steady_state()
    tof = float(net_rates[-1])  # Net flux through final product-forming step

    # Campbell's Degree of Rate Control X_RC,i = d(ln TOF) / d(-ΔG‡_i / kBT)
    kbt = KB_EV_PER_K * temperature_K
    delta_ga = -1e-3  # Perturb transition state energy by -1 meV (stabilize TS_i while keeping K_eq fixed!)
    x_rc: Dict[str, float] = {}
    if abs(tof) > 1e-30:
        for i, st in enumerate(elementary_steps):
            shifts = np.zeros(len(elementary_steps), dtype=float)
            shifts[i] = delta_ga
            _, pert_rates = _steady_state(shifts)
            tof_pert = float(pert_rates[-1])
            if tof * tof_pert > 0:
                d_ln_tof = math.log(abs(tof_pert) / abs(tof))
                d_dimless = -delta_ga / kbt
                x_rc[str(st.get("name", f"step_{i + 1}"))] = round(d_ln_tof / d_dimless, 4)
            else:
                x_rc[str(st.get("name", f"step_{i + 1}"))] = 0.0

    cov_dict = {sp: round(float(theta_ss[i]), 6) for i, sp in enumerate(species_names)}
    cov_dict["*"] = round(max(0.0, 1.0 - sum(cov_dict.values())), 6)

    return {
        "temperature_K": temperature_K,
        "steady_state_coverages": cov_dict,
        "elementary_net_rates_s_inv": {
            str(st.get("name", f"step_{i + 1}")): float(net_rates[i]) for i, st in enumerate(elementary_steps)
        },
        "tof_s_inv": tof,
        "degree_of_rate_control": x_rc,
    }
