"""Workflow 4A: Reliable Staged Funnel Global Minimum Search Engine for Surface Adsorbates.

Implements a 3-stage deterministic + agent-extensible optimization funnel:
  Stage 1 (`coarse`): Enumerate all symmetry-distinct sites × anchors × rotations × tilts (+ custom
                      agent-proposed binding modes), run fast VASP coarse screening on Hoffman2.
  Stage 2 (`fine`):   Sync converged `CONTCAR`s, filter desorbed/clashed states, deduplicate relaxed
                      basins by adsorbate-surface coordination fingerprint, optionally spawn symmetry-breaking
                      rattled perturbations around top basins, and run tight production VASP relaxations
                      on all unique basins within `energy_window_eV` of the current minimum.
  Stage 3 (`freq`):   Run harmonic vibrational check (`IBRION=5`) on the winning Global Minimum (and
                      near-degenerate isomers within 0.10 eV) to confirm 0 imaginary modes and rank by ΔG(T).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ase.io
import numpy as np
from ase import Atoms

from chatdft.config import ConnectionManager
from chatdft.storage import JobRecord, ProjectStore
from chatdft.structure import (
    AdsorptionSite,
    auto_kpoints_for_slab,
    build_adsorbate_atoms,
    build_slab,
    detect_site_migration,
    enumerate_adsorption_sites,
    write_poscar,
)
from chatdft.structure.sites import _place_adsorbate_on_site, _pose_fingerprint
from chatdft.vasp import build_vasp_kwargs, parse_outcar, render_ase_single_script
from chatdft.workflows.adsorption import stage_or_submit_adsorption_search

KB_EV_PER_K = 8.617333262e-5


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_") or "gmin"


class GlobalMinimumCampaign:
    """Manages iterative multi-stage Global Minimum search on a catalyst slab."""

    def __init__(
        self,
        *,
        campaign_id: str,
        store: ProjectStore,
        conn_manager: ConnectionManager,
        connection: Optional[str] = None,
    ):
        self.campaign_id = _slug(campaign_id)
        self.store = store
        self.conn_manager = conn_manager
        self.connection = connection
        self.meta_key = f"gmin:{self.campaign_id}"

    def get_state(self) -> Dict[str, Any]:
        return self.store.get_meta(
            self.meta_key,
            default={
                "campaign_id": self.campaign_id,
                "stage": "uninitialized",
                "adsorbate": "",
                "surface": "",
                "n_slab_atoms": 0,
                "lsol": False,
                "encut": 400,
                "energy_window_eV": 0.35,
                "temperature_K": 298.15,
                "history": [],
            },
        )

    def save_state(self, state: Dict[str, Any]) -> None:
        self.store.set_meta(self.meta_key, state)

    def initialize_coarse_round(
        self,
        slab_or_metal: Atoms | str,
        adsorbate: str,
        *,
        smiles: Optional[str] = None,
        surface_label: str = "",
        facet: str = "111",
        size: Tuple[int, int, int] = (3, 3, 4),
        anchors: Optional[Sequence[int]] = None,
        rotations_deg: Optional[Sequence[float]] = (0.0, 60.0, 120.0),
        tilts_deg: Sequence[float] = (0.0, 20.0),
        lsol: bool = False,
        encut: int = 400,
        energy_window_eV: float = 0.35,
        temperature_K: float = 298.15,
        submit: bool = False,
    ) -> List[JobRecord]:
        """Generate comprehensive initial candidate pool and stage/submit Stage 1 (`coarse_opt`)."""
        if isinstance(slab_or_metal, Atoms):
            slab = slab_or_metal.copy()
            surf_name = surface_label or slab.get_chemical_formula()
        else:
            p = Path(slab_or_metal)
            if p.exists() and p.is_file():
                slab = ase.io.read(str(p))
                surf_name = surface_label or p.stem
            else:
                slab = build_slab(slab_or_metal, facet=facet, size=size)
                surf_name = surface_label or f"{slab_or_metal}({facet})_{size[0]}x{size[1]}x{size[2]}"

        slab_save_dir = self.store.project_dir / "campaigns" / self.campaign_id
        slab_save_dir.mkdir(parents=True, exist_ok=True)
        write_poscar(slab, slab_save_dir / "slab_POSCAR", sort_elements=True)

        jobs = stage_or_submit_adsorption_search(
            slab,
            adsorbate,
            smiles=smiles,
            surface_label=surf_name,
            anchors=anchors,
            rotations_deg=rotations_deg,
            tilts_deg=tilts_deg,
            lsol=lsol,
            encut=encut,
            calc_stage="coarse_opt",
            group_id=f"{self.campaign_id}:coarse",
            store=self.store,
            conn_manager=self.conn_manager,
            connection=self.connection,
            submit=submit,
        )
        # Re-tag workflow as global_min for clear tracking
        for j in jobs:
            j.workflow = "global_min"
            self.store.upsert_job(j, refresh_manifest=False)
        self.store.write_manifest()

        state = {
            "campaign_id": self.campaign_id,
            "stage": "coarse",
            "adsorbate": adsorbate.rstrip("*"),
            "surface": surf_name,
            "slab_poscar": str(slab_save_dir / "slab_POSCAR"),
            "n_slab_atoms": len(slab),
            "lsol": lsol,
            "encut": encut,
            "energy_window_eV": energy_window_eV,
            "temperature_K": temperature_K,
            "history": [{"event": "initialized_coarse", "n_candidates": len(jobs), "submitted": submit}],
        }
        self.save_state(state)
        return jobs

    def add_custom_hypotheses(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        stage: str = "coarse_opt",
        submit: bool = False,
    ) -> List[JobRecord]:
        """Inject custom scientifically motivated poses (used by built-in agent OR Codex / Claude Code).

        Each spec dict supports:
          - `name`: e.g. `"bidentate_O_O_bridge"` or `"tilted_hollow_hbond"`
          - `poscar_path`: optional path to a custom-built POSCAR/XYZ/CIF
          - OR parametric placement:
              `site_id` (e.g. `"bridge_0"`) or `xy` (`[x, y]`),
              `anchor_index` (int), `height_A` (float), `rotation_deg` (float), `tilt_deg` (float),
              `rattle_std_A` (float, optional symmetry-breaking perturbation on adsorbate)
        """
        state = self.get_state()
        slab = ase.io.read(state["slab_poscar"])
        adsorbate = state["adsorbate"]
        sites = {s.site_id: s for s in enumerate_adsorption_sites(slab, symm_deduplicate=False)}
        ads_tpl, def_anc, def_h = build_adsorbate_atoms(adsorbate)

        cell_lengths = tuple(float(x) for x in slab.cell.lengths())
        eff_kpts = auto_kpoints_for_slab(cell_lengths)
        backend = self.conn_manager.get_backend(self.connection)
        grp = f"{self.campaign_id}:{'coarse' if 'coarse' in stage else 'fine'}"
        created: List[JobRecord] = []

        for idx, sp in enumerate(specs):
            cname = _slug(str(sp.get("name") or f"custom_{idx}"))
            if sp.get("poscar_path") and Path(sp["poscar_path"]).is_file():
                combined = ase.io.read(str(sp["poscar_path"]))
                site_type = str(sp.get("site_type", "custom"))
                min_d = 1.8
            else:
                if sp.get("site_id") and sp["site_id"] in sites:
                    site = sites[sp["site_id"]]
                else:
                    xy = sp.get("xy") or [float(slab.cell[0, 0] * 0.5), float(slab.cell[1, 1] * 0.5)]
                    z_top = float(slab.positions[:, 2].max())
                    site = AdsorptionSite(
                        site_id=cname,
                        site_type=str(sp.get("site_type", "custom")),
                        position_xyz=(float(xy[0]), float(xy[1]), z_top),
                    )
                anc = int(sp.get("anchor_index", def_anc))
                h = float(sp.get("height_A", def_h))
                rot = float(sp.get("rotation_deg", 0.0))
                tilt = float(sp.get("tilt_deg", 0.0))
                combined, min_d = _place_adsorbate_on_site(
                    slab, ads_tpl, site, anchor_index=anc, height_A=h, rotation_deg=rot, tilt_deg=tilt
                )
                rattle_std = float(sp.get("rattle_std_A", 0.0))
                if rattle_std > 0:
                    rng = np.random.default_rng(seed=42 + idx)
                    combined.positions[len(slab) :] += rng.normal(0.0, rattle_std, size=(len(ads_tpl), 3))
                site_type = site.site_type

            job_id = f"gmin_{self.campaign_id}_{cname}"
            jdir = self.store.job_dir("global_min", job_id)
            write_poscar(combined, jdir / "POSCAR", sort_elements=True)

            vasp_kw = build_vasp_kwargs(
                stage,
                symbols=combined.get_chemical_symbols(),
                encut=int(state.get("encut", 400)),
                kpts=eff_kpts,
                lsol=bool(state.get("lsol", False)),
                asymmetric_dipole=(not state.get("lsol", False)),
            )
            (jdir / "ase_run.py").write_text(render_ase_single_script(vasp_kw, use_vasp2=True), encoding="utf-8")
            (jdir / "job.sh").write_text(
                backend.render_job_script(job_name=job_id, run_commands=["python ase_run.py"]),
                encoding="utf-8",
            )

            rec = JobRecord(
                job_id=job_id,
                project=self.store.project,
                workflow="global_min",
                calc_type=stage,
                label=cname,
                species=f"{adsorbate}*",
                surface=state["surface"],
                site_type=site_type,
                group_id=grp,
                connection=backend.profile.name,
                local_dir=str(jdir),
                formula=combined.get_chemical_formula(),
                n_atoms=len(combined),
                incar_summary={"encut": vasp_kw["encut"], "kpts": vasp_kw["kpts"]},
                metrics={
                    "n_slab_atoms": len(slab),
                    "min_ads_slab_dist_A": min_d,
                    "rationale": sp.get("rationale", "Custom hypothesis"),
                },
            )
            if submit:
                sub = backend.submit_job(jdir, f"{self.store.project}/global_min/{job_id}", "job.sh")
                rec.remote_dir = sub.remote_dir
                rec.scheduler_job_id = sub.scheduler_job_id
                rec.status = "queued" if sub.ok else "failed"
                rec.error_message = sub.error
            self.store.upsert_job(rec, refresh_manifest=False)
            created.append(rec)

        self.store.write_manifest()
        return created

    def analyze_and_deduplicate_basins(self, group_suffix: str = "coarse") -> Dict[str, Any]:
        """Parse local OUTCAR/CONTCARs for a stage, collapse duplicate relaxed basins, and compute Boltzmann weights."""
        state = self.get_state()
        n_slab = int(state.get("n_slab_atoms", 0))
        temp_K = float(state.get("temperature_K", 298.15))
        jobs = self.store.list_jobs(group_id=f"{self.campaign_id}:{group_suffix}")

        converged_entries: List[Dict[str, Any]] = []
        pending_ids: List[str] = []
        failed_ids: List[str] = []

        for j in jobs:
            jdir = Path(j.local_dir) if j.local_dir else None
            if jdir and ((jdir / "OUTCAR").exists() or (jdir / "OUTCAR.gz").exists()):
                meta = parse_outcar(jdir)
                if meta.get("energy_eV") is not None:
                    j.energy_eV = float(meta["energy_eV"])
                    j.max_force_eV_A = meta.get("max_force_eV_A")
                    j.converged_electronic = meta.get("converged_electronic")
                    j.converged_ionic = meta.get("converged_ionic")
                    if j.status not in ("completed", "unconverged"):
                        j.status = "completed" if meta.get("converged_electronic") else "unconverged"
                    self.store.upsert_job(j, refresh_manifest=False)

            if j.energy_eV is not None and j.status == "completed":
                mig = {}
                fp: Tuple[float, ...] = ()
                if jdir and (jdir / "CONTCAR").is_file() and (jdir / "CONTCAR").stat().st_size > 20 and n_slab > 0:
                    rel_atoms = ase.io.read(str(jdir / "CONTCAR"))
                    init_atoms = ase.io.read(str(jdir / "POSCAR"))
                    mig = detect_site_migration(init_atoms, rel_atoms, n_slab)
                    fp = _pose_fingerprint(rel_atoms, n_slab)
                if not mig.get("desorbed", False):
                    converged_entries.append({"job": j, "fp": fp, "migration": mig})
                else:
                    failed_ids.append(j.job_id)
            elif j.status in ("staged", "submitted", "queued", "running"):
                pending_ids.append(j.job_id)
            else:
                failed_ids.append(j.job_id)

        self.store.write_manifest()
        converged_entries.sort(key=lambda x: float(x["job"].energy_eV))

        # Deduplicate relaxed structures that fell into the same energy + geometry basin
        unique_basins: List[Dict[str, Any]] = []
        for entry in converged_entries:
            j = entry["job"]
            fp = entry["fp"]
            merged_into = None
            for ub in unique_basins:
                de = abs(float(j.energy_eV) - float(ub["energy_eV"]))
                if de < 0.025 and fp and ub["_fp"] and len(fp) == len(ub["_fp"]):
                    fp_diff = max(abs(a - b) for a, b in zip(fp, ub["_fp"]))
                    if fp_diff < 0.12:
                        merged_into = ub
                        break
            if merged_into is not None:
                merged_into["duplicate_job_ids"].append(j.job_id)
            else:
                unique_basins.append(
                    {
                        "basin_rank": len(unique_basins) + 1,
                        "representative_job_id": j.job_id,
                        "label": j.label,
                        "initial_site_type": j.site_type,
                        "final_coordination": entry["migration"].get("final_coordination", j.site_type),
                        "migrated": entry["migration"].get("migrated", False),
                        "energy_eV": round(float(j.energy_eV), 6),
                        "gibbs_eV": j.gibbs_eV,
                        "max_force_eV_A": j.max_force_eV_A,
                        "local_dir": j.local_dir,
                        "duplicate_job_ids": [],
                        "_fp": fp,
                    }
                )

        # Compute relative energies & Boltzmann ensemble weights at T
        if unique_basins:
            e0 = unique_basins[0]["energy_eV"]
            kbt = KB_EV_PER_K * max(temp_K, 1.0)
            raw_w = [math.exp(-max(0.0, b["energy_eV"] - e0) / kbt) for b in unique_basins]
            z_part = sum(raw_w) or 1.0
            for b, w in zip(unique_basins, raw_w):
                b["delta_E_eV"] = round(b["energy_eV"] - e0, 4)
                b["boltzmann_pop"] = round(w / z_part, 4)
                b.pop("_fp", None)

        return {
            "campaign_id": self.campaign_id,
            "stage": group_suffix,
            "n_total": len(jobs),
            "n_pending": len(pending_ids),
            "n_failed_or_desorbed": len(failed_ids),
            "n_unique_basins": len(unique_basins),
            "global_minimum": unique_basins[0] if unique_basins else None,
            "basins": unique_basins,
        }

    def promote_to_fine_stage(
        self,
        *,
        max_basins: int = 5,
        energy_window_eV: Optional[float] = None,
        spawn_rattled_perturbations: bool = True,
        submit: bool = False,
    ) -> List[JobRecord]:
        """Promote top unique basins from `coarse` CONTCARs into tight `fine_opt` production VASP runs."""
        state = self.get_state()
        win = energy_window_eV if energy_window_eV is not None else float(state.get("energy_window_eV", 0.35))
        summary = self.analyze_and_deduplicate_basins("coarse")
        basins = [b for b in summary["basins"] if b["delta_E_eV"] <= win][:max_basins]
        if not basins:
            return []

        slab = ase.io.read(state["slab_poscar"])
        eff_kpts = auto_kpoints_for_slab(tuple(float(x) for x in slab.cell.lengths()))
        backend = self.conn_manager.get_backend(self.connection)
        fine_jobs: List[JobRecord] = []

        for rank_i, basin in enumerate(basins, start=1):
            src_dir = Path(basin["local_dir"])
            contcar = src_dir / "CONTCAR"
            atoms = ase.io.read(str(contcar if contcar.is_file() and contcar.stat().st_size > 20 else src_dir / "POSCAR"))

            variants: List[Tuple[str, Atoms]] = [(f"b{rank_i}_{basin['label']}", atoms)]
            if spawn_rattled_perturbations and rank_i <= 2 and len(atoms) > len(slab):
                # Add a gentle symmetry-breaking rattle (0.06 A) on adsorbate atoms of top-2 basins
                rattled = atoms.copy()
                fixed_set = {int(x) for c in rattled.constraints if hasattr(c, "index") for x in c.index}
                rng = np.random.default_rng(seed=100 + rank_i)
                for ia in range(len(rattled)):
                    if ia not in fixed_set and rattled[ia].symbol in ("H", "C", "N", "O", "S"):
                        rattled.positions[ia] += rng.normal(0.0, 0.06, size=3)
                variants.append((f"b{rank_i}_{basin['label']}_rattle", rattled))

            for vlabel, vatoms in variants:
                job_id = f"gmin_{self.campaign_id}_fine_{_slug(vlabel)}"
                jdir = self.store.job_dir("global_min", job_id)
                write_poscar(vatoms, jdir / "POSCAR", sort_elements=True)

                vasp_kw = build_vasp_kwargs(
                    "fine_opt",
                    symbols=vatoms.get_chemical_symbols(),
                    encut=int(state.get("encut", 400)),
                    kpts=eff_kpts,
                    lsol=bool(state.get("lsol", False)),
                    ediff=1e-6,
                    ediffg=-0.01,
                    asymmetric_dipole=(not state.get("lsol", False)),
                )
                (jdir / "ase_fine_opt.py").write_text(render_ase_single_script(vasp_kw, use_vasp2=True), encoding="utf-8")
                (jdir / "job.sh").write_text(
                    backend.render_job_script(job_name=job_id, run_commands=["python ase_fine_opt.py"]),
                    encoding="utf-8",
                )

                rec = JobRecord(
                    job_id=job_id,
                    project=self.store.project,
                    workflow="global_min",
                    calc_type="fine_opt",
                    label=vlabel,
                    species=f"{state['adsorbate']}*",
                    surface=state["surface"],
                    site_type=basin["final_coordination"],
                    parent_job_id=basin["representative_job_id"],
                    group_id=f"{self.campaign_id}:fine",
                    connection=backend.profile.name,
                    local_dir=str(jdir),
                    formula=vatoms.get_chemical_formula(),
                    n_atoms=len(vatoms),
                    incar_summary={"encut": vasp_kw["encut"], "kpts": vasp_kw["kpts"], "ediffg": -0.01},
                    metrics={"n_slab_atoms": int(state["n_slab_atoms"]), "coarse_rank": rank_i},
                )
                if submit:
                    sub = backend.submit_job(jdir, f"{self.store.project}/global_min/{job_id}", "job.sh")
                    rec.remote_dir = sub.remote_dir
                    rec.scheduler_job_id = sub.scheduler_job_id
                    rec.status = "queued" if sub.ok else "failed"
                    rec.error_message = sub.error
                self.store.upsert_job(rec, refresh_manifest=False)
                fine_jobs.append(rec)

        self.store.write_manifest()
        state["stage"] = "fine"
        state.setdefault("history", []).append({"event": "promoted_fine", "n_jobs": len(fine_jobs)})
        self.save_state(state)
        return fine_jobs

    def promote_winner_to_freq(self, *, top_k: int = 1, submit: bool = False) -> List[JobRecord]:
        """Stage/submit `IBRION=5` adsorbate-only frequency verification on the Global Minimum (slab frozen)."""
        import ase.constraints

        state = self.get_state()
        summary = self.analyze_and_deduplicate_basins("fine")
        if not summary["basins"]:
            summary = self.analyze_and_deduplicate_basins("coarse")
        winners = summary["basins"][:top_k]
        if not winners:
            return []

        slab = ase.io.read(state["slab_poscar"])
        slab_elems = set(slab.get_chemical_symbols())
        eff_kpts = auto_kpoints_for_slab(tuple(float(x) for x in slab.cell.lengths()))
        backend = self.conn_manager.get_backend(self.connection)
        freq_jobs: List[JobRecord] = []

        for idx, win in enumerate(winners, start=1):
            src_dir = Path(win["local_dir"])
            atoms = ase.io.read(str(src_dir / "CONTCAR" if (src_dir / "CONTCAR").is_file() else src_dir / "POSCAR"))
            # Freeze all metal slab atoms so VASP IBRION=5 displaces ONLY adsorbate atoms!
            ads_elems = {"H", "C", "N", "O", "S", "P", "F", "Cl"}
            freeze_idx = [
                i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym in slab_elems and sym not in ads_elems
            ]
            if freeze_idx:
                atoms.set_constraint([ase.constraints.FixAtoms(indices=freeze_idx)])

            job_id = f"gmin_{self.campaign_id}_freq_{idx}"
            jdir = self.store.job_dir("global_min", job_id)
            write_poscar(atoms, jdir / "POSCAR", sort_elements=False)

            vasp_kw = build_vasp_kwargs(
                "ads_freq",
                symbols=atoms.get_chemical_symbols(),
                encut=int(state.get("encut", 400)),
                kpts=eff_kpts,
                lsol=bool(state.get("lsol", False)),
            )
            (jdir / "ase_ads_freq.py").write_text(render_ase_single_script(vasp_kw, use_vasp2=True), encoding="utf-8")
            (jdir / "job.sh").write_text(
                backend.render_job_script(job_name=job_id, run_commands=["python ase_ads_freq.py"]),
                encoding="utf-8",
            )
            rec = JobRecord(
                job_id=job_id,
                project=self.store.project,
                workflow="global_min",
                calc_type="ads_freq",
                label=f"freq_{win['label']}",
                species=f"{state['adsorbate']}*",
                surface=state["surface"],
                parent_job_id=win["representative_job_id"],
                group_id=f"{self.campaign_id}:freq",
                connection=backend.profile.name,
                local_dir=str(jdir),
                formula=atoms.get_chemical_formula(),
                n_atoms=len(atoms),
            )
            if submit:
                sub = backend.submit_job(jdir, f"{self.store.project}/global_min/{job_id}", "job.sh")
                rec.remote_dir = sub.remote_dir
                rec.scheduler_job_id = sub.scheduler_job_id
                rec.status = "queued" if sub.ok else "failed"
            self.store.upsert_job(rec, refresh_manifest=False)
            freq_jobs.append(rec)

        self.store.write_manifest()
        state["stage"] = "freq"
        self.save_state(state)
        return freq_jobs
