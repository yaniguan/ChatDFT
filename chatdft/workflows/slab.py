"""Workflow 2: Surface Slab Construction (Asymmetric Vacuum or Symmetric VASPsol) & Geometry Optimization."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import auto_kpoints_for_slab, build_slab, write_poscar
from chatdft.vasp import build_vasp_kwargs, render_ase_single_script, validate_and_fix_incar


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "slab"


def stage_or_submit_slab(
    metal_or_path: str = "Pt",
    *,
    facet: str = "111",
    size: Tuple[int, int, int] = (3, 3, 4),
    vacuum_A: float = 15.0,
    fix_bottom_layers: int = 2,
    symmetric: bool = False,
    symmetric_c_A: float = 60.0,
    dopant: Optional[str] = None,
    n_dopants: int = 0,
    lsol: bool = False,
    encut: int = 400,
    kpts: Optional[Tuple[int, int, int]] = None,
    ivdw: int = 4,
    ediffg: float = -0.01,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    ntasks: Optional[int] = None,
    walltime: str = "24:00:00",
    highp: Optional[bool] = None,
    label: Optional[str] = None,
    incar_overrides: Optional[Dict[str, Any]] = None,
) -> JobRecord:
    """Build or load a slab, validate VASP inputs, and stage or submit to Hoffman2 / target backend."""
    slab = build_slab(
        metal_or_path,
        facet=facet,
        size=size,
        vacuum=vacuum_A,
        fix_bottom_layers=fix_bottom_layers,
        symmetric=symmetric,
        symmetric_c=symmetric_c_A,
        dopant=dopant,
        n_dopants=n_dopants,
    )

    surf_tag = label or (
        f"{metal_or_path}({facet})_{size[0]}x{size[1]}x{size[2]}"
        + (f"_dope{dopant}{n_dopants}" if dopant and n_dopants else "")
        + ("_symm" if symmetric else "")
        + ("_lsol" if lsol else "")
    )
    job_id = f"slab_{_slug(surf_tag)}"
    jdir = store.job_dir("slab", job_id)
    unique_elems = write_poscar(slab, jdir / "POSCAR", sort_elements=True)

    cell_lengths = tuple(float(x) for x in slab.cell.lengths())
    eff_kpts = kpts or auto_kpoints_for_slab(cell_lengths)
    vasp_kw = build_vasp_kwargs(
        "slab_opt",
        symbols=slab.get_chemical_symbols(),
        encut=encut,
        kpts=eff_kpts,
        lsol=lsol,
        ivdw=ivdw,
        ediffg=ediffg,
        asymmetric_dipole=(not symmetric and not lsol),
        overrides=incar_overrides,
    )

    _, issues, _ = validate_and_fix_incar(
        vasp_kw,
        unique_elems,
        len(slab),
        calc_type="geo",
        kpoints=f"{eff_kpts[0]} {eff_kpts[1]} {eff_kpts[2]}",
    )

    py_script = render_ase_single_script(vasp_kw, use_vasp2=True)
    (jdir / "ase_slab_opt.py").write_text(py_script, encoding="utf-8")

    backend = conn_manager.get_backend(connection)
    sh_script = backend.render_job_script(
        job_name=job_id,
        run_commands=["python ase_slab_opt.py"],
        ntasks=ntasks,
        walltime=walltime,
        highp=highp,
    )
    (jdir / "job.sh").write_text(sh_script, encoding="utf-8")

    rec = JobRecord(
        job_id=job_id,
        project=store.project,
        workflow="slab",
        calc_type="slab_opt",
        label=surf_tag,
        species="clean_slab",
        surface=surf_tag,
        connection=backend.profile.name,
        local_dir=str(jdir),
        formula=slab.get_chemical_formula(),
        n_atoms=len(slab),
        incar_summary={
            "encut": encut,
            "kpts": list(eff_kpts),
            "lsol": lsol,
            "ivdw": ivdw,
            "symmetric": symmetric,
        },
        metrics={"validation_issues": issues, "n_slab_atoms": len(slab)},
    )

    if submit:
        sub = backend.submit_job(jdir, f"{store.project}/slab/{job_id}", "job.sh")
        rec.remote_dir = sub.remote_dir
        if sub.ok:
            rec.scheduler_job_id = sub.scheduler_job_id
            rec.status = "queued" if backend.profile.type in ("cluster", "k8s") else "running"
        else:
            rec.status = "failed"
            rec.error_message = sub.error

    return store.upsert_job(rec)
