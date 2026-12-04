"""Workflow 8: Compact & High-Throughput Local Archiver for Managed Jobs & Arbitrary Remote Cluster Trees."""

from __future__ import annotations

import gzip
import json
import posixpath
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import ase.io

from chatdft.backends.base import HEAVY_SCRATCH_EXCLUDES
from chatdft.backends.cluster import ClusterBackend
from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.vasp import (
    parse_bader_acf,
    parse_doscar_dband,
    parse_icohp_lobster,
    parse_neb_profile,
    parse_outcar,
)
from chatdft.workflows.molecules import compute_gas_gibbs_locally


def compress_outcars_in_dir(root_dir: Path, remove_raw: bool = True) -> int:
    """Compress all raw `OUTCAR` files under `root_dir` into `OUTCAR.gz` (~15x smaller) after writing POTCAR.spec."""
    count = 0
    for outcar in list(root_dir.rglob("OUTCAR")):
        if not outcar.is_file():
            continue
        # Extract lightweight POTCAR metadata before compressing
        meta = parse_outcar(outcar.parent)
        if meta.get("elements"):
            spec = {
                "elements": meta["elements"],
                "zvals": meta.get("zvals", []),
                "ions_per_type": meta.get("ions_per_type", []),
            }
            (outcar.parent / "POTCAR.spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

        gz_path = outcar.with_name("OUTCAR.gz")
        with open(outcar, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        if remove_raw:
            outcar.unlink()
        count += 1

    # Also remove any accidentally present raw POTCAR or heavy scratch files locally
    for heavy_name in ("POTCAR", "WAVECAR", "CHGCAR", "CHGCAR_sum", "CHG", "AECCAR0", "AECCAR1", "AECCAR2", "PROCAR"):
        for hp in list(root_dir.rglob(heavy_name)):
            if hp.is_file():
                hp.unlink()
    return count


def populate_job_metrics_from_local_dir(job: JobRecord) -> JobRecord:
    """Parse all available compact outputs in `job.local_dir` and enrich `JobRecord` fields."""
    d = Path(job.local_dir)
    if not d.is_dir():
        return job

    # 1. Standard OUTCAR / OUTCAR.gz
    out_meta = parse_outcar(d)
    if not out_meta.get("found") and (d / "01_opt").is_dir():
        out_meta = parse_outcar(d / "01_opt")

    if out_meta.get("found"):
        if out_meta.get("energy_eV") is not None:
            job.energy_eV = float(out_meta["energy_eV"])
        job.e_fermi_eV = out_meta.get("e_fermi_eV")
        job.fermi_shift_eV = out_meta.get("fermi_shift_eV")
        job.nelect = out_meta.get("nelect") or job.nelect
        job.max_force_eV_A = out_meta.get("max_force_eV_A")
        job.converged_electronic = out_meta.get("converged_electronic")
        job.converged_ionic = out_meta.get("converged_ionic")
        if out_meta.get("real_frequencies_cm1"):
            job.frequencies_cm1 = out_meta["real_frequencies_cm1"]
            job.n_imaginary_modes = int(out_meta.get("n_imaginary_modes", 0))
            job.metrics["imag_frequencies_cm1"] = out_meta.get("imag_frequencies_cm1", [])

    # Check 02_freq if chained molecule job
    if (d / "02_freq").is_dir():
        f_meta = parse_outcar(d / "02_freq")
        if f_meta.get("found"):
            job.frequencies_cm1 = f_meta.get("real_frequencies_cm1", [])
            job.n_imaginary_modes = int(f_meta.get("n_imaginary_modes", 0))
            job.metrics["imag_frequencies_cm1"] = f_meta.get("imag_frequencies_cm1", [])

    # 2. Gas molecule IdealGasThermo
    if job.workflow == "molecule":
        th = compute_gas_gibbs_locally(d, species_hint=job.species)
        if th.get("ok") or "gibbs_eV" in th:
            job.zpe_eV = th.get("zpe_eV")
            job.enthalpy_eV = th.get("enthalpy_eV")
            job.ts_entropy_eV = th.get("ts_eV")
            job.gibbs_eV = th.get("gibbs_eV")

    # 3. Bader ACF.dat
    bader = parse_bader_acf(d)
    if bader.get("found"):
        job.metrics["bader_adsorbate_charge_e"] = bader.get("adsorbate_net_charge_e")
        (d / "bader_summary.json").write_text(json.dumps(bader, indent=2), encoding="utf-8")

    # 4. DOSCAR d-band center
    dos = parse_doscar_dband(d)
    if dos.get("found"):
        job.metrics["d_band_center_eV"] = dos.get("d_band_center_eV")
        job.metrics["d_band_width_eV"] = dos.get("d_band_width_eV")
        # Save compact JSON without raw huge DOSCAR if desired
        (d / "dos_summary.json").write_text(
            json.dumps(
                {
                    "e_fermi_eV": dos["e_fermi_eV"],
                    "d_band_center_eV": dos["d_band_center_eV"],
                    "d_band_width_eV": dos["d_band_width_eV"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 5. LOBSTER ICOHP
    icohp = parse_icohp_lobster(d)
    if icohp.get("found"):
        job.metrics["sum_minus_icohp_eV"] = icohp.get("sum_minus_icohp_eV")
        (d / "cohp_summary.json").write_text(json.dumps(icohp, indent=2), encoding="utf-8")

    # 6. Work function locpot_z.json
    if (d / "locpot_z.json").is_file():
        wf_data = json.loads((d / "locpot_z.json").read_text(encoding="utf-8"))
        job.metrics["work_function_eV"] = wf_data.get("work_function_eV")

    # 7. NEB profile
    if job.calc_type == "cineb":
        neb = parse_neb_profile(d)
        if neb.get("found"):
            job.metrics.update(
                {
                    "barrier_forward_eV": neb["barrier_forward_eV"],
                    "barrier_reverse_eV": neb["barrier_reverse_eV"],
                    "delta_e_eV": neb["delta_e_eV"],
                    "ts_image_index": neb["ts_image_index"],
                }
            )

    # Update formula / n_atoms if missing
    for sf in (d / "CONTCAR", d / "POSCAR", d / "00" / "POSCAR"):
        if sf.is_file() and sf.stat().st_size > 20:
            try:
                atoms = ase.io.read(str(sf))
                job.formula = atoms.get_chemical_formula()
                job.n_atoms = len(atoms)
                break
            except Exception:
                pass

    # Write compact per-job summary.json
    (d / "summary.json").write_text(
        json.dumps(
            {
                "job_id": job.job_id,
                "workflow": job.workflow,
                "calc_type": job.calc_type,
                "status": job.status,
                "formula": job.formula,
                "energy_eV": job.energy_eV,
                "gibbs_eV": job.gibbs_eV,
                "max_force_eV_A": job.max_force_eV_A,
                "converged_electronic": job.converged_electronic,
                "converged_ionic": job.converged_ionic,
                "n_imaginary_modes": job.n_imaginary_modes,
                "metrics": job.metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return job


class ArchiveManager:
    """Synchronizes active cluster jobs and imports arbitrary remote Hoffman2 calculation trees compactly."""

    def __init__(self, store: ProjectStore, conn_manager: ConnectionManager):
        self.store = store
        self.conn_manager = conn_manager

    def sync_project_jobs(
        self,
        *,
        connection: Optional[str] = None,
        compress_outcar: bool = True,
    ) -> Dict[str, Any]:
        """Batch-poll all active jobs on target connection and pull + compress finished outputs."""
        all_jobs = self.store.list_jobs()
        target_jobs = [
            j
            for j in all_jobs
            if (connection is None or j.connection == connection)
            and j.status in ("submitted", "queued", "running", "unconverged")
            and j.remote_dir
        ]
        if not target_jobs:
            return {"polled": 0, "newly_archived": 0, "active_remaining": 0, "statuses": {}}

        # Group by connection name so multi-backend projects work seamlessly
        by_conn: Dict[str, List[JobRecord]] = {}
        for j in target_jobs:
            by_conn.setdefault(j.connection, []).append(j)

        newly_archived = 0
        active_rem = 0
        status_map: Dict[str, str] = {}

        for conn_name, jobs_grp in by_conn.items():
            backend = self.conn_manager.get_backend(conn_name)
            poll_map = backend.poll_jobs(jobs_grp)
            for j in jobs_grp:
                pr = poll_map.get(j.job_id)
                if not pr:
                    continue
                j.status = pr.status
                status_map[j.job_id] = pr.status
                if pr.status in ("queued", "running", "submitted"):
                    active_rem += 1
                elif pr.status in ("completed", "unconverged", "failed") and not j.archived:
                    inc_dos = j.calc_type in ("dos", "pdos")
                    backend.fetch_compact_outputs(j.remote_dir, Path(j.local_dir), include_doscar=inc_dos)
                    populate_job_metrics_from_local_dir(j)
                    if compress_outcar:
                        # Keep raw OUTCAR only inside Surface Charging point dirs if user runs legacy plot-sc_yg.py,
                        # or compress everywhere since our parser reads OUTCAR.gz seamlessly!
                        compress_outcars_in_dir(Path(j.local_dir), remove_raw=(j.workflow != "surface_charging"))
                    j.archived = pr.status == "completed"
                    newly_archived += 1
                self.store.upsert_job(j, refresh_manifest=False)

        self.store.write_manifest()
        return {
            "polled": len(target_jobs),
            "newly_archived": newly_archived,
            "active_remaining": active_rem,
            "statuses": status_map,
        }

    def import_remote_tree(
        self,
        remote_root: str,
        *,
        connection: Optional[str] = None,
        compress_outcar: bool = True,
        max_depth: int = 5,
    ) -> Dict[str, Any]:
        """Discover and compactly archive ALL VASP calculations under any remote directory on Hoffman2.

        Streams lightweight files (`INCAR`, `KPOINTS`, `POSCAR`, `CONTCAR`, `OSZICAR`, `OUTCAR`, `vasp.out`,
        `ACF.dat`, `charge.dat`, `neb.dat`, `ICOHPLIST.lobster`, `*.pickle`, `*.sh`, `*.py`) in ONE single
        compressed tar stream over SSH, skipping giant `WAVECAR`/`CHGCAR`/`AECCAR*`/`PROCAR`/`LOCPOT` files!
        """
        backend = self.conn_manager.get_backend(connection)
        if not isinstance(backend, ClusterBackend) and not hasattr(backend, "ssh"):
            raise ValueError(f"Connection '{backend.profile.name}' does not support SSH remote tree import.")

        rroot = remote_root.rstrip("/")
        archive_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", posixpath.basename(rroot)) or "remote_import"
        dest_root = self.store.jobs_root / "imported" / archive_slug
        dest_root.mkdir(parents=True, exist_ok=True)

        excludes = list(HEAVY_SCRATCH_EXCLUDES) + ["POTCAR", "vasprun.xml", "DOSCAR"]
        downloaded = backend.ssh.download_tar_stream(
            rroot, dest_root, exclude_patterns=excludes, max_depth=max_depth
        )

        # Discover every leaf calculation directory under dest_root
        calc_dirs = sorted(
            {
                p.parent
                for p in dest_root.rglob("*")
                if p.name in ("OUTCAR", "OUTCAR.gz", "neb.dat") and p.is_file()
            }
        )

        imported_jobs: List[str] = []
        for cdir in calc_dirs:
            # Skip individual NEB 00..08 image subdirs if parent is a CI-NEB dir
            if re.fullmatch(r"\d{2}", cdir.name) and ((cdir.parent / "INCAR").is_file() or (cdir.parent / "neb.dat").is_file()):
                continue

            rel = cdir.relative_to(dest_root).as_posix()
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", rel).strip("_") or archive_slug
            job_id = f"imp_{archive_slug}_{slug}"[:80]

            # Infer calc_type heuristically
            calc_type = "geo"
            workflow = "imported"
            if (cdir / "ACF.dat").is_file():
                calc_type = "bader"
                workflow = "electronic"
            elif (cdir / "ICOHPLIST.lobster").is_file():
                calc_type = "cohp"
                workflow = "electronic"
            elif (cdir / "nelect.pickle").is_file():
                calc_type = "sc_point"
                workflow = "surface_charging"
            elif any(d.is_dir() and re.fullmatch(r"\d{2}", d.name) for d in cdir.iterdir()):
                calc_type = "cineb"
                workflow = "ts"

            rec = JobRecord(
                job_id=job_id,
                project=self.store.project,
                workflow=workflow,
                calc_type=calc_type,
                label=rel if rel != "." else archive_slug,
                species=cdir.name,
                group_id=f"import:{archive_slug}",
                connection=backend.profile.name,
                local_dir=str(cdir),
                remote_dir=posixpath.join(rroot, "" if rel == "." else rel),
                status="completed",
                archived=True,
            )
            populate_job_metrics_from_local_dir(rec)
            if rec.converged_electronic is False:
                rec.status = "unconverged"
            if compress_outcar:
                compress_outcars_in_dir(cdir, remove_raw=(workflow != "surface_charging"))
            self.store.upsert_job(rec, refresh_manifest=False)
            imported_jobs.append(job_id)

        self.store.write_manifest()
        return {
            "remote_root": rroot,
            "local_archive_dir": str(dest_root),
            "files_transferred": len(downloaded),
            "calculations_indexed": len(imported_jobs),
            "job_ids": imported_jobs,
        }
