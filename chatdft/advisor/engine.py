"""Workflow 9: Real-Time Project State Diagnostic & Next-Step Calculation Guidance Engine."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import ase.formula

from chatdft.ml import diagnose_scf_trajectory
from chatdft.storage import ProjectStore
from chatdft.vasp import diagnose_failed_outcar, read_text_maybe_gz


class ProjectAdvisor:
    """Evaluates live DFT project state, diagnoses issues, checks reference completeness, and guides next steps."""

    def __init__(self, store: ProjectStore):
        self.store = store

    def generate_guidance(self) -> Dict[str, Any]:
        jobs = self.store.list_jobs()
        sc_fits = self.store.list_sc_fits()

        counts = self.store.summary_counts()
        alerts: List[Dict[str, Any]] = []
        next_steps: List[Dict[str, Any]] = []

        if not jobs:
            next_steps.append(
                {
                    "priority": "high",
                    "category": "bootstrap",
                    "title": "Initialize Reference Gas Molecules & Clean Catalyst Slab",
                    "rationale": "Project is currently empty. Start by submitting gas-phase references (H2, H2O, CO, CO2) and optimizing your clean slab.",
                    "cli_command": "chatdft mol H2 H2O CO CO2 --submit && chatdft slab Pt --facet 111 --submit",
                }
            )
            return {
                "project": self.store.project,
                "summary": counts,
                "alerts": alerts,
                "next_steps": next_steps,
            }

        # 1. Diagnose failed, error_queued, or unconverged jobs
        for j in jobs:
            if j.status in ("failed", "error_queued", "unconverged"):
                fixes = []
                scf_diag = None
                if j.local_dir:
                    jdir = Path(j.local_dir)
                    oc_txt = read_text_maybe_gz(jdir / "OUTCAR")
                    if oc_txt:
                        fixes = diagnose_failed_outcar(oc_txt)
                    if (jdir / "OSZICAR").is_file():
                        d_scf = diagnose_scf_trajectory(jdir / "OSZICAR")
                        if d_scf.get("diagnosis") not in ("no_scf_data", None):
                            scf_diag = d_scf
                if fixes:
                    msg = fixes[0]["explanation"]
                    patch = fixes[0]["incar_patches"]
                elif scf_diag and scf_diag["diagnosis"] != "healthy":
                    msg = (
                        f"SCF Neural+FFT diagnosis: `{scf_diag['diagnosis']}` "
                        f"(confidence={scf_diag['confidence']:.2f}, est_remaining_steps={scf_diag['estimated_remaining_steps']})."
                    )
                    patch = scf_diag["recommended_incar_patch"] or {"ALGO": "All", "AMIX": 0.1, "BMIX": 0.0001}
                else:
                    msg = j.error_message or f"Job status is '{j.status}' — inspect OUTCAR/job.err."
                    patch = {"ALGO": "All", "AMIX": 0.1, "BMIX": 0.0001}
                alert_entry: Dict[str, Any] = {
                    "severity": "error",
                    "job_id": j.job_id,
                    "title": f"{j.label or j.job_id} ({j.status})",
                    "detail": msg,
                    "recommended_fix": patch,
                }
                if scf_diag is not None:
                    alert_entry["scf_diagnosis"] = scf_diag
                alerts.append(alert_entry)

            # 2. Check imaginary frequencies on minima vs transition states
            if j.status == "completed" and j.calc_type in ("mol_opt_freq", "ads_freq", "freq"):
                imag = j.metrics.get("imag_frequencies_cm1", [])
                severe_imag = [w for w in imag if w > 50.0]
                if severe_imag:
                    alerts.append(
                        {
                            "severity": "warning",
                            "job_id": j.job_id,
                            "title": f"Imaginary mode(s) on minimum `{j.label}`: {severe_imag} cm⁻¹",
                            "detail": "Perturb atoms along the imaginary eigenvector (or rattle by 0.05 Å) and re-optimize with EDIFFG=-0.01.",
                        }
                    )
            elif j.status == "completed" and j.calc_type == "ts_freq":
                if j.n_imaginary_modes != 1:
                    alerts.append(
                        {
                            "severity": "warning",
                            "job_id": j.job_id,
                            "title": f"TS `{j.label}` has {j.n_imaginary_modes} imaginary modes (expected 1)",
                            "detail": "Refine saddle point with VTST Dimer (`ICHAIN=2`, tighter `EDIFF=1e-7, EDIFFG=-0.01`).",
                        }
                    )

        # 3. Audit Reference Completeness (Clean Slab + Gas Molecules) for Adsorption / Global-Min jobs
        completed_slabs = [j for j in jobs if j.workflow == "slab" and j.status == "completed" and j.energy_eV is not None]
        completed_gases = {
            j.species: j for j in jobs if j.workflow == "molecule" and j.status == "completed" and j.energy_eV is not None
        }
        ads_jobs = [j for j in jobs if j.workflow in ("adsorption", "global_min") and j.species.endswith("*")]

        if ads_jobs and not completed_slabs:
            surf = ads_jobs[0].surface or "Pt"
            next_steps.append(
                {
                    "priority": "high",
                    "category": "reference",
                    "title": f"Optimize Clean Slab Reference for `{surf}`",
                    "rationale": "Adsorbate calculations exist, but no converged clean slab reference was found to compute ΔE_ads.",
                    "cli_command": f"chatdft slab {surf.split('(')[0]} --project {self.store.project} --submit",
                }
            )

        needed_gases = set()
        for j in ads_jobs:
            sp = j.species.rstrip("*")
            try:
                elems = set(Counter(ase.formula.Formula(sp).count()).keys())
            except Exception:
                elems = set()
            if "H" in elems and "H2" not in completed_gases:
                needed_gases.add("H2")
            if "O" in elems and "H2O" not in completed_gases and "O2" not in completed_gases:
                needed_gases.add("H2O")
                needed_gases.add("H2")
            if "C" in elems and "CO" not in completed_gases and "CO2" not in completed_gases:
                needed_gases.add("CO")
            if "N" in elems and "N2" not in completed_gases:
                needed_gases.add("N2")

        if needed_gases:
            g_str = " ".join(sorted(needed_gases))
            next_steps.append(
                {
                    "priority": "high",
                    "category": "reference",
                    "title": f"Submit Missing Gas-Phase Gibbs References: {g_str}",
                    "rationale": "Required to close thermodynamic adsorption & CHE reaction free energy cycles.",
                    "cli_command": f"chatdft mol {g_str} --project {self.store.project} --submit",
                }
            )

        # 4. Workflow Progression Recommendations
        if completed_slabs and not ads_jobs:
            sl = completed_slabs[0]
            next_steps.append(
                {
                    "priority": "medium",
                    "category": "adsorption",
                    "title": f"Enumerate Adsorption Sites or Launch Global-Min Search on `{sl.label}`",
                    "rationale": f"Clean slab `{sl.label}` is converged (E = {sl.energy_eV:.4f} eV).",
                    "cli_command": f"chatdft ads {sl.local_dir} CO --project {self.store.project} --submit",
                }
            )

        # Check coarse Global-Min groups ready for fine promotion
        coarse_groups = {
            j.group_id for j in jobs if j.workflow == "global_min" and j.group_id.endswith(":coarse") and j.status == "completed"
        }
        fine_groups = {j.group_id for j in jobs if j.workflow == "global_min" and j.group_id.endswith(":fine")}
        for cg in sorted(coarse_groups):
            cid = cg.split(":")[0]
            active_in_cg = [j for j in jobs if j.group_id == cg and j.status in ("queued", "running")]
            if not active_in_cg and f"{cid}:fine" not in fine_groups:
                next_steps.append(
                    {
                        "priority": "high",
                        "category": "global_min",
                        "title": f"Promote Coarse Basins of `{cid}` to Tight Production Relaxation",
                        "rationale": "All coarse screening jobs finished. Deduplicate basins and refine top candidates.",
                        "cli_command": f"chatdft global-min promote-fine --campaign {cid} --project {self.store.project} --submit",
                    }
                )

        # Check converged lowest-energy adsorbates ready for Surface Charging, Electronic Structure, or TS
        completed_ads = [j for j in ads_jobs if j.status == "completed" and j.energy_eV is not None]
        if completed_ads:
            best_ads = min(completed_ads, key=lambda x: float(x.energy_eV))
            has_sc = any(j.workflow == "surface_charging" for j in jobs)
            has_elec = any(j.workflow == "electronic" and j.parent_job_id == best_ads.job_id for j in jobs)

            if not has_sc:
                next_steps.append(
                    {
                        "priority": "medium",
                        "category": "electrochemistry",
                        "title": f"Run Surface Charging NELECT Sweep on Global Min `{best_ads.label}`",
                        "rationale": "Obtain grand-canonical G(U) parabola, PZC, and differential capacitance for constant-potential electrocatalysis.",
                        "cli_command": f"chatdft sc run {best_ads.local_dir} --label {best_ads.species.rstrip('*')} --project {self.store.project} --submit",
                    }
                )
            if not has_elec:
                next_steps.append(
                    {
                        "priority": "medium",
                        "category": "electronic",
                        "title": f"Submit Bader Charge + PDOS + COHP Analysis on `{best_ads.label}`",
                        "rationale": "Quantify interfacial charge transfer Δq, metal d-band center ε_d, and bond -ICOHP.",
                        "cli_command": f"chatdft elec {best_ads.local_dir} --types bader dos cohp --project {self.store.project} --submit",
                    }
                )

        # Check Surface Charging groups ready to fit G(U) parabola
        sc_groups = {j.group_id for j in jobs if j.workflow == "surface_charging"}
        fitted_groups = {f.group_id for f in sc_fits}
        for sg in sorted(sc_groups - fitted_groups):
            done_pts = [j for j in jobs if j.group_id == sg and j.status == "completed"]
            if len(done_pts) >= 3:
                next_steps.append(
                    {
                        "priority": "high",
                        "category": "electrochemistry",
                        "title": f"Fit G(U) Parabola for Completed Surface Charging Group `{sg}`",
                        "rationale": f"{len(done_pts)} NELECT points are converged and ready for quadratic G(U) fitting.",
                        "cli_command": f"chatdft sc fit {sg} --project {self.store.project}",
                    }
                )

        # Check CI-NEB jobs ready for Dimer refinement & TS frequency confirmation
        neb_done = [j for j in jobs if j.calc_type == "cineb" and j.status == "completed"]
        dimer_parents = {j.parent_job_id for j in jobs if j.calc_type == "dimer"}
        for nj in neb_done:
            if nj.job_id not in dimer_parents:
                next_steps.append(
                    {
                        "priority": "high",
                        "category": "transition_state",
                        "title": f"Launch VTST Dimer & TS Frequency Verification from CI-NEB `{nj.label}`",
                        "rationale": "Confirm exact first-order saddle point (1 imaginary mode) and tighten ΔE‡.",
                        "cli_command": f"chatdft ts dimer {nj.job_id} --project {self.store.project} --submit",
                    }
                )

        return {
            "project": self.store.project,
            "summary": counts,
            "alerts": alerts,
            "next_steps": next_steps,
        }
