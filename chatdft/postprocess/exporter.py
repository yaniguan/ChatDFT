"""Workflow 10D: Multi-Sheet Excel (.xlsx), CSV, and Publication LaTeX `booktabs` Exporters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from chatdft.storage import ProjectStore


def export_project_excel(store: ProjectStore, out_path: Optional[Path | str] = None) -> Path:
    """Export all project calculations, thermo, SC parabolas, electronic props, and TS barriers to `.xlsx`."""
    dest = Path(out_path) if out_path else (store.exports_root / f"{store.project}_results.xlsx")
    dest.parent.mkdir(parents=True, exist_ok=True)

    jobs = store.list_jobs()
    sc_fits = store.list_sc_fits()

    all_rows = [
        {
            "job_id": j.job_id,
            "workflow": j.workflow,
            "calc_type": j.calc_type,
            "label": j.label,
            "species": j.species,
            "surface": j.surface,
            "site_type": j.site_type,
            "status": j.status,
            "formula": j.formula,
            "energy_eV": j.energy_eV,
            "zpe_eV": j.zpe_eV,
            "gibbs_eV": j.gibbs_eV,
            "max_force_eV_A": j.max_force_eV_A,
            "n_imaginary_modes": j.n_imaginary_modes,
            "scheduler_job_id": j.scheduler_job_id,
            "local_dir": j.local_dir,
            "remote_dir": j.remote_dir,
        }
        for j in jobs
    ]

    mol_rows = [
        {
            "species": j.species,
            "formula": j.formula,
            "status": j.status,
            "E_DFT_eV": j.energy_eV,
            "ZPE_eV": j.zpe_eV,
            "H_eV": j.enthalpy_eV,
            "TS_eV": j.ts_entropy_eV,
            "G_eV": j.gibbs_eV,
            "geometry": j.metrics.get("geometry"),
            "sigma": j.metrics.get("symmetrynumber"),
            "spin": j.metrics.get("spin"),
            "P_Pa": j.metrics.get("pressure_Pa"),
        }
        for j in jobs
        if j.workflow == "molecule"
    ]

    sc_rows = [
        {
            "group_id": f.group_id,
            "label": f.label,
            "ref_nelect": f.ref_nelect,
            "a_eV_V2": f.a_eV_V2,
            "b_eV_V": f.b_eV_V,
            "c_G_at_0V_SHE_eV": f.c_eV,
            "PZC_SHE_V": f.pzc_she_V,
            "PZC_RHE_V": f.pzc_rhe_V,
            "G_at_PZC_eV": f.energy_at_pzc_eV,
            "Capacitance_e_per_V": f.capacitance_e_V,
            "R2": f.r2_g,
        }
        for f in sc_fits
    ]

    elec_rows = [
        {
            "job_id": j.job_id,
            "label": j.label,
            "calc_type": j.calc_type,
            "status": j.status,
            "bader_ads_charge_e": j.metrics.get("bader_adsorbate_charge_e"),
            "d_band_center_eV": j.metrics.get("d_band_center_eV"),
            "d_band_width_eV": j.metrics.get("d_band_width_eV"),
            "sum_minus_icohp_eV": j.metrics.get("sum_minus_icohp_eV"),
            "work_function_eV": j.metrics.get("work_function_eV"),
        }
        for j in jobs
        if j.workflow == "electronic"
    ]

    ts_rows = [
        {
            "job_id": j.job_id,
            "label": j.label,
            "calc_type": j.calc_type,
            "status": j.status,
            "energy_eV": j.energy_eV,
            "barrier_forward_eV": j.metrics.get("barrier_forward_eV"),
            "barrier_reverse_eV": j.metrics.get("barrier_reverse_eV"),
            "delta_e_eV": j.metrics.get("delta_e_eV"),
            "n_imaginary_modes": j.n_imaginary_modes,
        }
        for j in jobs
        if j.workflow == "ts"
    ]

    with pd.ExcelWriter(dest, engine="openpyxl") as writer:
        pd.DataFrame(all_rows or [{"info": "No jobs yet"}]).to_excel(writer, sheet_name="All_Jobs", index=False)
        if mol_rows:
            pd.DataFrame(mol_rows).to_excel(writer, sheet_name="Gas_Gibbs", index=False)
        if sc_rows:
            pd.DataFrame(sc_rows).to_excel(writer, sheet_name="Surface_Charging", index=False)
        if elec_rows:
            pd.DataFrame(elec_rows).to_excel(writer, sheet_name="Electronic", index=False)
        if ts_rows:
            pd.DataFrame(ts_rows).to_excel(writer, sheet_name="Transition_States", index=False)

    return dest


def format_latex_booktabs(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[str],
    *,
    caption: str = "DFT Calculation Summary",
    label: str = "tab:dft_summary",
) -> str:
    """Format a list of result dicts into a publication-ready LaTeX `booktabs` table."""
    col_spec = "l" + "r" * max(0, len(columns) - 1)
    header = " & ".join(str(c).replace("_", "\\_") for c in columns) + " \\\\"
    body_lines: List[str] = []
    for r in rows:
        cells: List[str] = []
        for c in columns:
            val = r.get(c, "—")
            if isinstance(val, float):
                cells.append(f"{val:.3f}")
            elif val is None:
                cells.append("—")
            else:
                cells.append(str(val).replace("_", "\\_"))
        body_lines.append("    " + " & ".join(cells) + " \\\\")

    return "\n".join(
        [
            "\\begin{table}[htbp]",
            "  \\centering",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            f"  \\begin{{tabular}}{{{col_spec}}}",
            "    \\toprule",
            f"    {header}",
            "    \\midrule",
            *body_lines,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
