"""Workflow 3: Exhaustive Symmetry-Aware Adsorption Site Enumeration, Batch Submission, & ΔE_ads Evaluation."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ase.formula
import ase.io
from ase import Atoms

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import (
    auto_kpoints_for_slab,
    build_slab,
    detect_site_migration,
    generate_adsorption_candidates,
    write_poscar,
)
from chatdft.vasp import build_vasp_kwargs, render_ase_single_script


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "ads"


def stage_or_submit_adsorption_search(
    slab_or_metal: Atoms | str,
    adsorbate: str,
    *,
    smiles: Optional[str] = None,
    surface_label: str = "",
    facet: str = "111",
    size: Tuple[int, int, int] = (3, 3, 4),
    site_types: Sequence[str] = ("ontop", "bridge", "hollow"),
    symm_deduplicate: bool = True,
    anchors: Optional[Sequence[int]] = None,
    rotations_deg: Optional[Sequence[float]] = None,
    tilts_deg: Sequence[float] = (0.0,),
    lsol: bool = False,
    encut: int = 400,
    kpts: Optional[Tuple[int, int, int]] = None,
    ivdw: int = 4,
    ediffg: float = -0.02,
    calc_stage: str = "ads_opt",  # "coarse_opt" or "ads_opt"
    parent_slab_job_id: Optional[str] = None,
    group_id: Optional[str] = None,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    ntasks: Optional[int] = None,
    walltime: str = "24:00:00",
    highp: Optional[bool] = None,
) -> List[JobRecord]:
    """Enumerate all unique adsorption sites & poses on a slab and stage/submit batch optimizations."""
    if isinstance(slab_or_metal, Atoms):
        slab = slab_or_metal.copy()
        surf_name = surface_label or slab.get_chemical_formula()
    else:
        p = Path(slab_or_metal)
        if p.exists() and p.is_file():
            slab = ase.io.read(str(p))
            surf_name = surface_label or p.parent.name or p.stem
        else:
            slab = build_slab(slab_or_metal, facet=facet, size=size)
            surf_name = surface_label or f"{slab_or_metal}({facet})_{size[0]}x{size[1]}x{size[2]}"

    candidates = generate_adsorption_candidates(
        slab,
        adsorbate,
        smiles=smiles,
        site_types=site_types,
        symm_deduplicate=symm_deduplicate,
        anchors=anchors,
        rotations_deg=rotations_deg,
        tilts_deg=tilts_deg,
    )

    cell_lengths = tuple(float(x) for x in slab.cell.lengths())
    eff_kpts = kpts or auto_kpoints_for_slab(cell_lengths)
    backend = conn_manager.get_backend(connection)
    batch_grp = group_id or f"ads_{_slug(surf_name)}_{_slug(adsorbate)}"
    records: List[JobRecord] = []

    for cand in candidates:
        job_id = f"ads_{_slug(surf_name)}_{_slug(cand.candidate_id)}"
        jdir = store.job_dir("adsorption", job_id)
        # Write unsorted copy in inputs_unsorted.vasp for exact slab/adsorbate index split, and sorted POSCAR for VASP
        ase.io.write(str(jdir / "initial_pose.traj"), cand.atoms)
        write_poscar(cand.atoms, jdir / "POSCAR", sort_elements=True)

        vasp_kw = build_vasp_kwargs(
            calc_stage,
            symbols=cand.atoms.get_chemical_symbols(),
            encut=encut,
            kpts=eff_kpts,
            lsol=lsol,
            ivdw=ivdw,
            ediffg=ediffg,
            asymmetric_dipole=(not lsol),
        )
        py_script = render_ase_single_script(vasp_kw, use_vasp2=True)
        (jdir / "ase_ads_opt.py").write_text(py_script, encoding="utf-8")

        sh_script = backend.render_job_script(
            job_name=job_id,
            run_commands=["python ase_ads_opt.py"],
            ntasks=ntasks,
            walltime=walltime,
            highp=highp,
        )
        (jdir / "job.sh").write_text(sh_script, encoding="utf-8")

        rec = JobRecord(
            job_id=job_id,
            project=store.project,
            workflow="adsorption",
            calc_type=calc_stage,
            label=cand.candidate_id,
            species=f"{cand.adsorbate}*",
            surface=surf_name,
            site_type=cand.site.site_type,
            parent_job_id=parent_slab_job_id,
            group_id=batch_grp,
            connection=backend.profile.name,
            local_dir=str(jdir),
            formula=cand.atoms.get_chemical_formula(),
            n_atoms=len(cand.atoms),
            incar_summary={"encut": vasp_kw["encut"], "kpts": vasp_kw["kpts"], "lsol": lsol, "ivdw": ivdw},
            metrics={
                "site_id": cand.site.site_id,
                "site_xyz": list(cand.site.position_xyz),
                "chemical_env": cand.site.chemical_env,
                "anchor_index": cand.anchor_index,
                "anchor_symbol": cand.anchor_symbol,
                "rotation_deg": cand.rotation_deg,
                "tilt_deg": cand.tilt_deg,
                "mode": cand.mode,
                "min_ads_slab_dist_A": cand.min_ads_slab_dist_A,
                "n_slab_atoms": len(slab),
            },
        )

        if submit:
            sub = backend.submit_job(jdir, f"{store.project}/adsorption/{job_id}", "job.sh")
            rec.remote_dir = sub.remote_dir
            if sub.ok:
                rec.scheduler_job_id = sub.scheduler_job_id
                rec.status = "queued" if backend.profile.type in ("cluster", "k8s") else "running"
            else:
                rec.status = "failed"
                rec.error_message = sub.error

        store.upsert_job(rec, refresh_manifest=False)
        records.append(rec)

    store.write_manifest()
    return records


def compute_stoichiometric_reference_energy(
    adsorbate_formula: str,
    gas_energies: Dict[str, float],
) -> Optional[float]:
    """Resolve exact gas-phase reference energy μ(C_x H_y O_z N_w) using direct gas match or CHE basis (CO2/CO, H2O, H2, N2).

    Never hardcodes `0.5 * E(H2)` for non-hydrogen adsorbates!
    """
    clean = adsorbate_formula.strip().rstrip("*")
    if clean in gas_energies:
        return float(gas_energies[clean])

    counts = Counter(ase.formula.Formula(clean).count())
    # Standard electrocatalysis / thermocatalysis basis:
    #   H -> 0.5 * E(H2)
    #   O -> E(H2O) - E(H2)   (or 0.5 * E(O2) if O2 provided without H2O)
    #   C -> E(CO) - μ(O)     (or E(CO2) - 2*μ(O), or E(CH4) - 4*μ(H))
    #   N -> 0.5 * E(N2)      (or E(NH3) - 3*μ(H))
    mu_el: Dict[str, float] = {}
    if "H2" in gas_energies:
        mu_el["H"] = 0.5 * gas_energies["H2"]
    if "H2O" in gas_energies and "H" in mu_el:
        mu_el["O"] = gas_energies["H2O"] - 2.0 * mu_el["H"]
    elif "O2" in gas_energies:
        mu_el["O"] = 0.5 * gas_energies["O2"]

    if "CO" in gas_energies and "O" in mu_el:
        mu_el["C"] = gas_energies["CO"] - mu_el["O"]
    elif "CO2" in gas_energies and "O" in mu_el:
        mu_el["C"] = gas_energies["CO2"] - 2.0 * mu_el["O"]
    elif "CH4" in gas_energies and "H" in mu_el:
        mu_el["C"] = gas_energies["CH4"] - 4.0 * mu_el["H"]

    if "N2" in gas_energies:
        mu_el["N"] = 0.5 * gas_energies["N2"]
    elif "NH3" in gas_energies and "H" in mu_el:
        mu_el["N"] = gas_energies["NH3"] - 3.0 * mu_el["H"]

    if all(el in mu_el for el in counts):
        return sum(cnt * mu_el[el] for el, cnt in counts.items())
    return None


def rank_adsorption_group(
    store: ProjectStore,
    group_id: str,
    *,
    slab_energy_eV: Optional[float] = None,
    gas_energies: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Rank all adsorption jobs in `group_id` by energy, compute ΔE_ads, and detect site migration."""
    jobs = store.list_jobs(group_id=group_id)
    if not jobs:
        return []

    # Auto-discover slab reference & gas references in ProjectStore if not explicitly passed
    all_jobs = store.list_jobs()
    if slab_energy_eV is None:
        surf = jobs[0].surface
        slab_cands = [
            j.energy_eV
            for j in all_jobs
            if j.workflow == "slab" and j.energy_eV is not None and (j.surface == surf or j.label == surf)
        ]
        if slab_cands:
            slab_energy_eV = min(slab_cands)

    gas_map = dict(gas_energies or {})
    for j in all_jobs:
        if j.workflow == "molecule" and j.energy_eV is not None:
            gas_map.setdefault(j.species, j.energy_eV)
            gas_map.setdefault(j.formula, j.energy_eV)

    ranked: List[Dict[str, Any]] = []
    e_min = min((j.energy_eV for j in jobs if j.energy_eV is not None), default=None)

    for j in jobs:
        ads_name = j.species.rstrip("*")
        e_ref_gas = compute_stoichiometric_reference_energy(ads_name, gas_map) if ads_name else None
        e_ads = None
        if j.energy_eV is not None and slab_energy_eV is not None and e_ref_gas is not None:
            e_ads = round(j.energy_eV - slab_energy_eV - e_ref_gas, 4)
        rel_e = round(j.energy_eV - e_min, 4) if (j.energy_eV is not None and e_min is not None) else None

        # Check migration if CONTCAR exists
        mig: Dict[str, Any] = {}
        jdir = Path(j.local_dir) if j.local_dir else None
        n_slab = int(j.metrics.get("n_slab_atoms", 0))
        if jdir and (jdir / "POSCAR").is_file() and (jdir / "CONTCAR").is_file() and (jdir / "CONTCAR").stat().st_size > 20 and n_slab > 0:
            try:
                init_a = ase.io.read(str(jdir / "POSCAR"))
                rel_a = ase.io.read(str(jdir / "CONTCAR"))
                mig = detect_site_migration(init_a, rel_a, n_slab)
            except Exception:
                pass

        ranked.append(
            {
                "job_id": j.job_id,
                "label": j.label,
                "site_type": j.site_type,
                "status": j.status,
                "energy_eV": j.energy_eV,
                "delta_E_rel_eV": rel_e,
                "E_ads_eV": e_ads,
                "max_force_eV_A": j.max_force_eV_A,
                **mig,
            }
        )

    ranked.sort(key=lambda r: (r["energy_eV"] is None, r["energy_eV"] if r["energy_eV"] is not None else 1e9))
    return ranked
