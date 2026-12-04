"""Workflow 6: Global Transition State Search (IS/FS Pairs -> Hungarian IDPP -> Parallel VTST CI-NEB -> Dimer -> TS Freq)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ase.constraints
import ase.io
from ase import Atoms

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import (
    align_endpoint_atoms,
    auto_kpoints_for_slab,
    build_idpp_neb_images,
    generate_modecar_string,
    sort_atoms_preserving_constraints,
    write_poscar,
)
from chatdft.vasp import (
    build_vasp_kwargs,
    detect_spin_settings,
    format_incar_dict,
    format_kpoints_gamma,
    parse_neb_profile,
    render_ase_single_script,
    render_potcar_assembler_shell,
)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "ts"


def _load_endpoint(item: Atoms | str | Path) -> Tuple[Atoms, Optional[Path]]:
    if isinstance(item, Atoms):
        return item.copy(), None
    p = Path(item)
    if p.is_dir():
        sfile = p / "CONTCAR" if (p / "CONTCAR").is_file() and (p / "CONTCAR").stat().st_size > 20 else p / "POSCAR"
        oc = p / "OUTCAR" if (p / "OUTCAR").is_file() else None
        return ase.io.read(str(sfile)), oc
    return ase.io.read(str(p)), (p.parent / "OUTCAR" if (p.parent / "OUTCAR").is_file() else None)


def stage_or_submit_cineb(
    initial_state: Atoms | str | Path,
    final_state: Atoms | str | Path,
    *,
    reaction_label: str = "IS_to_FS",
    n_images: int = 5,
    cores_per_image: int = 8,
    encut: int = 400,
    kpts: Optional[Tuple[int, int, int]] = None,
    lsol: bool = False,
    ivdw: int = 4,
    spring: float = -5.0,
    ediffg: float = -0.05,
    nsw: int = 200,
    group_id: str = "global_ts",
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    walltime: str = "24:00:00",
    highp: Optional[bool] = None,
) -> JobRecord:
    """Prepare a true multi-rank parallel VTST CI-NEB job (`00..0{N+1}`) matching Hoffman2 `/forsub/neb`."""
    is_raw, is_outcar = _load_endpoint(initial_state)
    fs_raw, fs_outcar = _load_endpoint(final_state)

    # Group elements identically on IS first, then Hungarian-match FS to IS so POTCAR blocks & indices match 1:1
    is_sorted = sort_atoms_preserving_constraints(is_raw)
    is_aligned, fs_aligned, rmsd_A = align_endpoint_atoms(is_sorted, fs_raw)
    images = build_idpp_neb_images(is_aligned, fs_aligned, n_images=n_images)

    job_id = f"neb_{_slug(reaction_label)}"
    jdir = store.job_dir("ts", job_id)

    unique_elems: List[str] = []
    for idx, img in enumerate(images):
        sub = jdir / f"{idx:02d}"
        sub.mkdir(parents=True, exist_ok=True)
        elems = write_poscar(img, sub / "POSCAR", sort_elements=False)
        if idx == 0:
            unique_elems = elems
            if is_outcar and is_outcar.is_file():
                shutil.copy2(is_outcar, sub / "OUTCAR")
        elif idx == len(images) - 1 and fs_outcar and fs_outcar.is_file():
            shutil.copy2(fs_outcar, sub / "OUTCAR")

    eff_kpts = kpts or auto_kpoints_for_slab(tuple(float(x) for x in is_aligned.cell.lengths()))
    spin_kw = detect_spin_settings(is_aligned.get_chemical_symbols())
    incar_params: Dict[str, Any] = {
        "SYSTEM": f"CI-NEB {reaction_label}",
        "ENCUT": encut,
        "PREC": "Normal",
        "ALGO": "Fast",
        "GGA": "PE",
        "ISMEAR": 2,
        "SIGMA": 0.1,
        "EDIFF": 1e-5,
        "EDIFFG": ediffg,
        "NELM": 60,
        "NPAR": 4,
        "LREAL": "Auto",
        "LWAVE": False,
        "LCHARG": False,
        "ISPIN": spin_kw.get("ispin", 1),
        # VTST CI-NEB controls
        "IMAGES": n_images,
        "ICHAIN": 0,
        "LCLIMB": True,
        "SPRING": spring,
        "IBRION": 3,
        "POTIM": 0.0,
        "IOPT": 3,  # VTST Quick-Min (robust far from TS; user can switch IOPT=1 LBFGS near convergence)
        "ISIF": 2,
        "NSW": nsw,
    }
    if ivdw:
        incar_params["IVDW"] = ivdw
    if lsol:
        incar_params.update({"LSOL": True, "TAU": 0.0, "LAMBDA_D_K": 9.6, "EB_K": 78.4})

    (jdir / "INCAR").write_text(format_incar_dict(incar_params, f"VTST CI-NEB ({n_images} images)"), encoding="utf-8")
    (jdir / "KPOINTS").write_text(format_kpoints_gamma(eff_kpts), encoding="utf-8")

    total_ranks = int(n_images) * int(cores_per_image)
    backend = conn_manager.get_backend(connection)
    potcar_cmd = render_potcar_assembler_shell(unique_elems)
    sh_code = backend.render_job_script(
        job_name=job_id,
        run_commands=[
            potcar_cmd,
            "${VASP_COMMAND}",
        ],
        ntasks=total_ranks,
        walltime=walltime,
        highp=highp,
        exclusive=True,
    )
    (jdir / "job.sh").write_text(sh_code, encoding="utf-8")

    rec = JobRecord(
        job_id=job_id,
        project=store.project,
        workflow="ts",
        calc_type="cineb",
        label=reaction_label,
        species=reaction_label,
        group_id=group_id,
        connection=backend.profile.name,
        local_dir=str(jdir),
        formula=is_aligned.get_chemical_formula(),
        n_atoms=len(is_aligned),
        incar_summary={"encut": encut, "kpts": list(eff_kpts), "images": n_images, "lclimb": True, "lsol": lsol},
        metrics={"n_images": n_images, "cores_per_image": cores_per_image, "endpoint_rmsd_A": rmsd_A},
    )

    if submit:
        sub = backend.submit_job(jdir, f"{store.project}/ts/{job_id}", "job.sh")
        rec.remote_dir = sub.remote_dir
        if sub.ok:
            rec.scheduler_job_id = sub.scheduler_job_id
            rec.status = "queued" if backend.profile.type in ("cluster", "k8s") else "running"
        else:
            rec.status = "failed"
            rec.error_message = sub.error

    return store.upsert_job(rec)


def stage_or_submit_global_ts_search(
    pathway_candidates: Sequence[Dict[str, Any]],
    *,
    n_images: int = 5,
    cores_per_image: int = 8,
    encut: int = 400,
    lsol: bool = False,
    group_id: str = "global_ts_campaign",
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
) -> List[JobRecord]:
    """Batch-launch competing reaction pathways (`[{"label": ..., "initial": ..., "final": ...}, ...]`) to find the Global TS."""
    jobs: List[JobRecord] = []
    for idx, cand in enumerate(pathway_candidates):
        lbl = str(cand.get("label") or f"pathway_{idx + 1}")
        rec = stage_or_submit_cineb(
            cand["initial"],
            cand["final"],
            reaction_label=lbl,
            n_images=n_images,
            cores_per_image=cores_per_image,
            encut=encut,
            lsol=lsol,
            group_id=group_id,
            store=store,
            conn_manager=conn_manager,
            connection=connection,
            submit=submit,
        )
        jobs.append(rec)
    return jobs


def stage_or_submit_dimer_from_neb(
    neb_job_id_or_dir: str | Path,
    *,
    encut: int = 400,
    lsol: bool = False,
    ediffg: float = -0.02,
    nsw: int = 250,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    ntasks: Optional[int] = None,
) -> JobRecord:
    """Extract highest-energy image + tangent `MODECAR` from a CI-NEB directory and launch VTST Dimer refinement."""
    neb_rec = store.get_job(str(neb_job_id_or_dir))
    neb_dir = Path(neb_rec.local_dir) if neb_rec else Path(neb_job_id_or_dir)
    prof = parse_neb_profile(neb_dir)
    img_dirs = sorted([d for d in neb_dir.iterdir() if d.is_dir() and re.fullmatch(r"\d{2}", d.name)])
    if len(img_dirs) < 3:
        raise ValueError(f"Need >= 3 image directories (00..0N) in {neb_dir}")

    ts_idx = int(prof.get("ts_image_index", len(img_dirs) // 2))
    ts_idx = max(1, min(ts_idx, len(img_dirs) - 2))

    def _read_img(d: Path) -> Atoms:
        c = d / "CONTCAR"
        return ase.io.read(str(c if c.is_file() and c.stat().st_size > 20 else d / "POSCAR"))

    prev_img = _read_img(img_dirs[ts_idx - 1])
    ts_img = _read_img(img_dirs[ts_idx])
    next_img = _read_img(img_dirs[ts_idx + 1])
    modecar_txt = generate_modecar_string(prev_img, ts_img, next_img)

    base_lbl = neb_rec.label if neb_rec else neb_dir.name
    job_id = f"dimer_{_slug(base_lbl)}"
    jdir = store.job_dir("ts", job_id)
    unique_elems = write_poscar(ts_img, jdir / "POSCAR", sort_elements=False)
    (jdir / "MODECAR").write_text(modecar_txt, encoding="utf-8")

    eff_kpts = auto_kpoints_for_slab(tuple(float(x) for x in ts_img.cell.lengths()))
    spin_kw = detect_spin_settings(ts_img.get_chemical_symbols())
    incar_params: Dict[str, Any] = {
        "SYSTEM": f"VTST Dimer {base_lbl}",
        "ENCUT": encut,
        "PREC": "Accurate",
        "ALGO": "Fast",
        "GGA": "PE",
        "ISMEAR": 2,
        "SIGMA": 0.1,
        "EDIFF": 1e-7,
        "EDIFFG": ediffg,
        "NELM": 80,
        "NPAR": 4,
        "LREAL": "Auto",
        "LWAVE": False,
        "LCHARG": False,
        "ISPIN": spin_kw.get("ispin", 1),
        "ICHAIN": 2,  # VTST Dimer method
        "IBRION": 3,
        "POTIM": 0.0,
        "IOPT": 2,  # CG optimizer recommended for VTST Dimer
        "ISIF": 2,
        "NSW": nsw,
        "IVDW": 4,
    }
    if lsol:
        incar_params.update({"LSOL": True, "TAU": 0.0, "LAMBDA_D_K": 9.6, "EB_K": 78.4})

    (jdir / "INCAR").write_text(format_incar_dict(incar_params, "VTST Dimer Refinement"), encoding="utf-8")
    (jdir / "KPOINTS").write_text(format_kpoints_gamma(eff_kpts), encoding="utf-8")

    backend = conn_manager.get_backend(connection)
    sh_code = backend.render_job_script(
        job_name=job_id,
        run_commands=[render_potcar_assembler_shell(unique_elems), "${VASP_COMMAND}"],
        ntasks=ntasks,
    )
    (jdir / "job.sh").write_text(sh_code, encoding="utf-8")

    rec = JobRecord(
        job_id=job_id,
        project=store.project,
        workflow="ts",
        calc_type="dimer",
        label=f"dimer_{base_lbl}",
        species=base_lbl,
        parent_job_id=neb_rec.job_id if neb_rec else None,
        group_id=neb_rec.group_id if neb_rec else "global_ts",
        connection=backend.profile.name,
        local_dir=str(jdir),
        formula=ts_img.get_chemical_formula(),
        n_atoms=len(ts_img),
        metrics={"source_ts_image": ts_idx},
    )
    if submit:
        sub = backend.submit_job(jdir, f"{store.project}/ts/{job_id}", "job.sh")
        rec.remote_dir = sub.remote_dir
        rec.scheduler_job_id = sub.scheduler_job_id
        rec.status = "queued" if sub.ok else "failed"
    return store.upsert_job(rec)


def stage_or_submit_ts_freq(
    ts_job_id_or_dir: str | Path,
    *,
    encut: int = 400,
    lsol: bool = False,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
) -> JobRecord:
    """Verify saddle point has exactly 1 imaginary frequency (`IBRION=5` with metal slab frozen)."""
    ts_rec = store.get_job(str(ts_job_id_or_dir))
    src_dir = Path(ts_rec.local_dir) if ts_rec else Path(ts_job_id_or_dir)
    sfile = src_dir / "CONTCAR" if (src_dir / "CONTCAR").is_file() and (src_dir / "CONTCAR").stat().st_size > 20 else src_dir / "POSCAR"
    atoms = ase.io.read(str(sfile))

    ads_elems = {"H", "C", "N", "O", "S", "P", "F", "Cl"}
    freeze_idx = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym not in ads_elems]
    if freeze_idx and len(freeze_idx) < len(atoms):
        atoms.set_constraint([ase.constraints.FixAtoms(indices=freeze_idx)])

    base_lbl = ts_rec.label if ts_rec else src_dir.name
    job_id = f"tsfreq_{_slug(base_lbl)}"
    jdir = store.job_dir("ts", job_id)
    write_poscar(atoms, jdir / "POSCAR", sort_elements=False)

    eff_kpts = auto_kpoints_for_slab(tuple(float(x) for x in atoms.cell.lengths()))
    vasp_kw = build_vasp_kwargs("ts_freq", symbols=atoms.get_chemical_symbols(), encut=encut, kpts=eff_kpts, lsol=lsol)
    (jdir / "ase_ts_freq.py").write_text(render_ase_single_script(vasp_kw, use_vasp2=True), encoding="utf-8")

    backend = conn_manager.get_backend(connection)
    (jdir / "job.sh").write_text(
        backend.render_job_script(job_name=job_id, run_commands=["python ase_ts_freq.py"]),
        encoding="utf-8",
    )
    rec = JobRecord(
        job_id=job_id,
        project=store.project,
        workflow="ts",
        calc_type="ts_freq",
        label=f"ts_freq_{base_lbl}",
        species=base_lbl,
        parent_job_id=ts_rec.job_id if ts_rec else None,
        group_id=ts_rec.group_id if ts_rec else "global_ts",
        connection=backend.profile.name,
        local_dir=str(jdir),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
    )
    if submit:
        sub = backend.submit_job(jdir, f"{store.project}/ts/{job_id}", "job.sh")
        rec.remote_dir = sub.remote_dir
        rec.scheduler_job_id = sub.scheduler_job_id
        rec.status = "queued" if sub.ok else "failed"
    return store.upsert_job(rec)
