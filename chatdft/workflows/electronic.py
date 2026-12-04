"""Workflow 7: Batch Electronic Structure Calculations (Bader Charge, 2-Step PDOS, LOBSTER COHP, Work Function, ELF, CDD)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import ase.io
from ase import Atoms

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import auto_kpoints_for_slab, write_poscar
from chatdft.vasp import (
    build_vasp_kwargs,
    render_ase_single_script,
    render_cohp_lobster_script,
    render_dos_two_step_script,
    render_work_function_post_snippet,
)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "elec"


def _resolve_input_structure(item: Atoms | str | Path | JobRecord) -> Tuple[Atoms, str, Optional[str]]:
    if isinstance(item, JobRecord):
        d = Path(item.local_dir)
        sfile = d / "CONTCAR" if (d / "CONTCAR").is_file() and (d / "CONTCAR").stat().st_size > 20 else d / "POSCAR"
        return ase.io.read(str(sfile)), (item.label or item.job_id), item.job_id
    if isinstance(item, Atoms):
        return item.copy(), item.get_chemical_formula(), None
    p = Path(item)
    if p.is_dir():
        sfile = p / "CONTCAR" if (p / "CONTCAR").is_file() and (p / "CONTCAR").stat().st_size > 20 else p / "POSCAR"
        return ase.io.read(str(sfile)), p.name, None
    return ase.io.read(str(p)), p.stem, None


def stage_or_submit_electronic_batch(
    targets: Sequence[Atoms | str | Path | JobRecord],
    *,
    calc_types: Sequence[str] = ("bader",),  # subset of ("bader", "dos", "cohp", "wf", "elf")
    encut: int = 450,
    kpts: Optional[Tuple[int, int, int]] = None,
    lsol: bool = False,
    ivdw: int = 4,
    clean_heavy_scratch_on_finish: bool = True,
    group_id: str = "elec_batch",
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    ntasks: Optional[int] = None,
    walltime: str = "16:00:00",
) -> List[JobRecord]:
    """Batch-prepare & submit Bader charge, 2-step PDOS, LOBSTER COHP, Work Function, or ELF jobs."""
    backend = conn_manager.get_backend(connection)
    created: List[JobRecord] = []

    for item in targets:
        atoms, base_label, parent_id = _resolve_input_structure(item)
        eff_kpts = kpts or auto_kpoints_for_slab(tuple(float(x) for x in atoms.cell.lengths()))
        syms = atoms.get_chemical_symbols()

        for ct_raw in calc_types:
            ct = ct_raw.lower().strip()
            job_id = f"elec_{ct}_{_slug(base_label)}"
            jdir = store.job_dir("electronic", job_id)
            write_poscar(atoms, jdir / "POSCAR", sort_elements=True)

            run_cmds: List[str] = []
            if ct == "bader":
                kw = build_vasp_kwargs("bader", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                (jdir / "ase_bader.py").write_text(render_ase_single_script(kw, use_vasp2=True), encoding="utf-8")
                run_cmds = [
                    "python ase_bader.py",
                    '"${CHGSUM_BIN}" AECCAR0 AECCAR2',
                    '"${BADER_BIN}" CHGCAR -ref CHGCAR_sum',
                    "awk '{print $5}' ACF.dat > charge.dat",
                ]
                if clean_heavy_scratch_on_finish:
                    run_cmds.append("rm -f AECCAR0 AECCAR1 AECCAR2 CHGCAR_sum WAVECAR")

            elif ct in ("dos", "pdos"):
                scf_kw = build_vasp_kwargs("dos_scf", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                nscf_kw = build_vasp_kwargs("dos_nscf", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                (jdir / "ase_dos_chain.py").write_text(render_dos_two_step_script(scf_kw, nscf_kw), encoding="utf-8")
                run_cmds = ["python ase_dos_chain.py"]
                if clean_heavy_scratch_on_finish:
                    run_cmds.append("rm -f 01_scf/WAVECAR 02_nscf/WAVECAR")

            elif ct in ("cohp", "lobster"):
                kw = build_vasp_kwargs("cohp", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                (jdir / "ase_cohp.py").write_text(render_cohp_lobster_script(kw), encoding="utf-8")
                run_cmds = [
                    "python ase_cohp.py",
                    '"${LOBSTER_BIN}"',
                ]
                if clean_heavy_scratch_on_finish:
                    run_cmds.append("rm -f WAVECAR")

            elif ct in ("wf", "work_function"):
                kw = build_vasp_kwargs("wf", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                (jdir / "ase_wf.py").write_text(render_ase_single_script(kw, use_vasp2=True), encoding="utf-8")
                run_cmds = [
                    "python ase_wf.py",
                    render_work_function_post_snippet(),
                ]

            elif ct == "elf":
                kw = build_vasp_kwargs("elf", symbols=syms, encut=encut, kpts=eff_kpts, lsol=lsol, ivdw=ivdw)
                (jdir / "ase_elf.py").write_text(render_ase_single_script(kw, use_vasp2=True), encoding="utf-8")
                run_cmds = ["python ase_elf.py"]
            else:
                raise ValueError(f"Unsupported electronic calc_type: {ct}")

            (jdir / "job.sh").write_text(
                backend.render_job_script(
                    job_name=job_id, run_commands=run_cmds, ntasks=ntasks, walltime=walltime
                ),
                encoding="utf-8",
            )

            rec = JobRecord(
                job_id=job_id,
                project=store.project,
                workflow="electronic",
                calc_type=ct,
                label=f"{base_label}:{ct}",
                species=base_label,
                parent_job_id=parent_id,
                group_id=group_id,
                connection=backend.profile.name,
                local_dir=str(jdir),
                formula=atoms.get_chemical_formula(),
                n_atoms=len(atoms),
                incar_summary={"calc_type": ct, "encut": encut, "kpts": list(eff_kpts), "lsol": lsol},
            )
            if submit:
                sub = backend.submit_job(jdir, f"{store.project}/electronic/{job_id}", "job.sh")
                rec.remote_dir = sub.remote_dir
                if sub.ok:
                    rec.scheduler_job_id = sub.scheduler_job_id
                    rec.status = "queued" if backend.profile.type in ("cluster", "k8s") else "running"
                else:
                    rec.status = "failed"
                    rec.error_message = sub.error

            store.upsert_job(rec, refresh_manifest=False)
            created.append(rec)

    store.write_manifest()
    return created
