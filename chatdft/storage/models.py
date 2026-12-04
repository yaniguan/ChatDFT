"""Data models for ChatDFT projects, jobs, structures, surface charging fits, and diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


JobState = Literal[
    "staged",
    "submitted",
    "queued",
    "running",
    "completed",
    "unconverged",
    "failed",
    "error_queued",
    "cancelled",
]


class JobRecord(BaseModel):
    """Single DFT calculation or chained job unit tracked locally and on cluster."""

    job_id: str  # deterministic slug / UID within project
    project: str = "default"
    workflow: str = "slab"  # molecule, slab, adsorption, global_min, surface_charging, ts, electronic, imported
    calc_type: str = "geo"  # geo, freq, mol_opt_freq, sc_point, cineb, dimer, ts_freq, bader, dos, cohp, wf, elf, cdd
    label: str = ""
    species: str = ""  # e.g. "H2", "CO*", "Pt(111)", "CO*->CHO*"
    surface: str = ""  # e.g. "Pt(111)-3x3x4"
    site_type: str = ""  # ontop, bridge, fcc, hcp, custom
    parent_job_id: Optional[str] = None
    group_id: str = ""  # batch / campaign / SC-parabola / global-min round group

    # Execution & remote info
    connection: str = "hoffman2"
    scheduler_job_id: str = ""
    local_dir: str = ""
    remote_dir: str = ""
    status: JobState = "staged"

    # Extracted scientific results (lightweight summary)
    formula: str = ""
    n_atoms: int = 0
    energy_eV: Optional[float] = None
    zpe_eV: Optional[float] = None
    gibbs_eV: Optional[float] = None
    enthalpy_eV: Optional[float] = None
    ts_entropy_eV: Optional[float] = None
    max_force_eV_A: Optional[float] = None
    e_fermi_eV: Optional[float] = None
    fermi_shift_eV: Optional[float] = None
    nelect: Optional[float] = None
    u_she_V: Optional[float] = None
    grand_energy_eV: Optional[float] = None
    converged_electronic: Optional[bool] = None
    converged_ionic: Optional[bool] = None
    n_imaginary_modes: int = 0
    frequencies_cm1: List[float] = Field(default_factory=list)

    # Extra workflow-specific structured metadata (Bader Δq, ε_d, ICOHP, barrier, migration, etc.)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    incar_summary: Dict[str, Any] = Field(default_factory=dict)
    archived: bool = False
    error_message: str = ""

    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class SurfaceChargingFit(BaseModel):
    """Fitted G(U_SHE) = a*U^2 + b*U + c parabola from surface charging sweep."""

    group_id: str
    project: str = "default"
    label: str = ""
    ref_nelect: float
    vacpot_V: float = 4.44
    ph: float = 13.0  # e.g. 0.05916 * pH shift (0.75 V at pH ~12.7 in Yani's script)
    rhe_shift_V: float = 0.75
    vaspsol_bug_corrected: bool = True

    # G(U_SHE) = a*U^2 + b*U + c
    a_eV_V2: float
    b_eV_V: float
    c_eV: float  # G at U_SHE = 0 V
    r2_g: float = 1.0

    pzc_she_V: float
    pzc_rhe_V: float
    energy_at_pzc_eV: float
    capacitance_e_V: float  # -2 * a (in e / V)

    # N_e(U_SHE) fit parameters
    cap_fit_abc: List[float] = Field(default_factory=list)
    points: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)

    def eval_g_she(self, u_she: float) -> float:
        return self.a_eV_V2 * (u_she**2) + self.b_eV_V * u_she + self.c_eV

    def eval_g_rhe(self, u_rhe: float, ph: Optional[float] = None) -> float:
        shift = 0.059159 * ph if ph is not None else self.rhe_shift_V
        u_she = u_rhe - shift
        return self.eval_g_she(u_she)
