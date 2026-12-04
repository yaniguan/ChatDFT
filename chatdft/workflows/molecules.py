"""Workflow 1: Batch Small Molecule Optimization + Vibrational Frequencies + IdealGasThermo Gibbs Free Energy."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import ase.io
from ase.thermochemistry import IdealGasThermo

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import build_gas_molecule, infer_gas_metadata, write_poscar
from chatdft.vasp import build_vasp_kwargs, parse_outcar, render_mol_opt_freq_script


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "mol"


def stage_or_submit_molecules(
    molecules: Sequence[str | Dict[str, Any]],
    *,
    store: ProjectStore,
    conn_manager: ConnectionManager,
    connection: Optional[str] = None,
    submit: bool = False,
    temperature_K: float = 298.15,
    pressure_Pa: float = 101325.0,
    use_liquid_h2o_vapor_pressure: bool = True,
    box_size_A: float = 20.0,
    encut: int = 400,
    ivdw: int = 0,
    ntasks: Optional[int] = None,
    walltime: str = "12:00:00",
    group_id: str = "gas_batch",
) -> List[JobRecord]:
    """Batch-prepare (and optionally submit) gas-phase opt -> freq -> Gibbs G(T,P) jobs.

    `molecules` accepts strings (`"H2"`, `"CO"`, `"H2O"`, `"CC(=O)C"`, `"my.xyz"`)
    or dicts `{"name": "Acetone", "smiles": "CC(=O)C", "pressure_Pa": 101325.0}`.
    """
    backend = conn_manager.get_backend(connection)
    conn_name = backend.profile.name
    records: List[JobRecord] = []

    for item in molecules:
        if isinstance(item, dict):
            spec = str(item.get("spec") or item.get("name") or item.get("formula"))
            label = str(item.get("name") or Path(spec).stem)
            smiles = item.get("smiles")
            item_p = item.get("pressure_Pa")
        else:
            spec = str(item)
            label = Path(spec).stem if Path(spec).exists() else spec
            smiles = None
            item_p = None

        atoms, meta = build_gas_molecule(spec, smiles=smiles, box_size=box_size_A)
        eff_p = float(item_p) if item_p is not None else float(pressure_Pa)
        if (
            item_p is None
            and use_liquid_h2o_vapor_pressure
            and meta.get("liquid_eq_pressure_Pa")
            and abs(temperature_K - 298.15) < 1.0
        ):
            eff_p = float(meta["liquid_eq_pressure_Pa"])

        job_id = f"mol_{_slug(label)}"
        jdir = store.job_dir("molecule", job_id)
        write_poscar(atoms, jdir / "POSCAR", sort_elements=True)

        syms = atoms.get_chemical_symbols()
        opt_kw = build_vasp_kwargs(
            "mol_opt", symbols=syms, encut=encut, ivdw=ivdw, explicit_spin=meta["spin"]
        )
        freq_kw = build_vasp_kwargs(
            "mol_freq", symbols=syms, encut=encut, ivdw=ivdw, explicit_spin=meta["spin"]
        )
        py_script = render_mol_opt_freq_script(
            opt_kw,
            freq_kw,
            geometry=meta["geometry"],
            symmetrynumber=meta["symmetrynumber"],
            spin=meta["spin"],
            temperature_K=temperature_K,
            pressure_Pa=eff_p,
        )
        (jdir / "ase_mol_opt_freq.py").write_text(py_script, encoding="utf-8")

        sh_script = backend.render_job_script(
            job_name=job_id,
            run_commands=["python ase_mol_opt_freq.py"],
            ntasks=ntasks or min(backend.profile.ntasks, 16),
            walltime=walltime,
        )
        (jdir / "job.sh").write_text(sh_script, encoding="utf-8")

        rec = JobRecord(
            job_id=job_id,
            project=store.project,
            workflow="molecule",
            calc_type="mol_opt_freq",
            label=label,
            species=label,
            group_id=group_id,
            connection=conn_name,
            local_dir=str(jdir),
            formula=atoms.get_chemical_formula(),
            n_atoms=len(atoms),
            incar_summary={"encut": encut, "kpts": [1, 1, 1], "spin": meta["spin"]},
            metrics={
                "geometry": meta["geometry"],
                "symmetrynumber": meta["symmetrynumber"],
                "spin": meta["spin"],
                "temperature_K": temperature_K,
                "pressure_Pa": eff_p,
            },
        )

        if submit:
            sub = backend.submit_job(jdir, f"{store.project}/molecule/{job_id}", "job.sh")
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


def compute_gas_gibbs_locally(
    job_dir: Path | str,
    *,
    species_hint: str = "",
    temperature_K: float = 298.15,
    pressure_Pa: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute or recompute IdealGasThermo G(T,P) at any (T, P) from synced `thermo.json` or `OUTCAR` + `CONTCAR`."""
    d = Path(job_dir)
    thermo_file = d / "thermo.json"
    if thermo_file.is_file() and pressure_Pa is None:
        cached = json.loads(thermo_file.read_text(encoding="utf-8"))
        if abs(float(cached.get("temperature_K", 0.0)) - temperature_K) < 1e-2:
            return cached

    # Read geometry from CONTCAR / POSCAR
    struct_path = d / "CONTCAR" if (d / "CONTCAR").is_file() and (d / "CONTCAR").stat().st_size > 10 else d / "POSCAR"
    if not struct_path.is_file():
        return {"ok": False, "error": f"No CONTCAR/POSCAR in {d}"}
    atoms = ase.io.read(str(struct_path))
    atoms_gas = atoms.copy()
    atoms_gas.set_pbc(False)
    meta = infer_gas_metadata(species_hint or atoms_gas.get_chemical_formula(), atoms_gas)

    # Read electronic energy from 01_opt/OUTCAR or root OUTCAR, and frequencies from 02_freq/OUTCAR or root OUTCAR
    opt_meta = parse_outcar(d / "01_opt") if (d / "01_opt").is_dir() else parse_outcar(d)
    freq_meta = parse_outcar(d / "02_freq") if (d / "02_freq").is_dir() else opt_meta
    e_dft = opt_meta.get("energy_eV")
    if e_dft is None:
        return {"ok": False, "error": "No DFT energy found in OUTCAR"}

    real_meV = freq_meta.get("real_frequencies_meV") or []
    n_atoms = len(atoms)
    geom = "monatomic" if n_atoms == 1 else meta["geometry"]
    if geom == "monatomic":
        vib_eV: List[float] = []
    else:
        n_expected = 3 * n_atoms - (5 if geom == "linear" else 6)
        sorted_eV = sorted([m * 1e-3 for m in real_meV], reverse=True)
        vib_eV = [max(v, 0.0015) for v in sorted_eV[: max(0, n_expected)]]

    eff_p = float(pressure_Pa) if pressure_Pa is not None else float(meta.get("liquid_eq_pressure_Pa") or 101325.0)
    igt = IdealGasThermo(
        vib_energies=vib_eV,
        potentialenergy=float(e_dft),
        atoms=atoms_gas,
        geometry=geom,
        symmetrynumber=int(meta["symmetrynumber"]),
        spin=float(meta["spin"]),
    )
    zpe = float(igt.get_ZPE_correction()) if vib_eV else 0.0
    h_val = float(igt.get_enthalpy(temperature=temperature_K, verbose=False))
    s_val = float(igt.get_entropy(temperature=temperature_K, pressure=eff_p, verbose=False))
    g_val = float(igt.get_gibbs_energy(temperature=temperature_K, pressure=eff_p, verbose=False))

    result = {
        "ok": True,
        "formula": atoms.get_chemical_formula(),
        "geometry": geom,
        "symmetrynumber": meta["symmetrynumber"],
        "spin": meta["spin"],
        "temperature_K": temperature_K,
        "pressure_Pa": eff_p,
        "energy_dft_eV": round(float(e_dft), 6),
        "zpe_eV": round(zpe, 6),
        "enthalpy_eV": round(h_val, 6),
        "ts_eV": round(temperature_K * s_val, 6),
        "gibbs_eV": round(g_val, 6),
        "real_frequencies_cm1": freq_meta.get("real_frequencies_cm1", []),
        "imag_frequencies_cm1": freq_meta.get("imag_frequencies_cm1", []),
    }
    (d / "thermo.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
