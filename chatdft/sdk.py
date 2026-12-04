"""High-level ChatDFT 2.0 Python SDK — One ergonomic facade over Connection Hub + all 10 DFT workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ase import Atoms

from chatdft.advisor import ProjectAdvisor
from chatdft.archive import ArchiveManager
from chatdft.backends.base import ConnectionCheck
from chatdft.config import ConnectionManager
from chatdft.harness import export_agent_harness
from chatdft.ml import (
    diagnose_scf_trajectory,
    load_training_benchmarks,
    parse_intent_query,
    predict_adsorption_energy,
    predict_surface_charging_params,
    score_hypothesis_alignment,
)
from chatdft.postprocess import (
    evaluate_che_pathway,
    export_project_excel,
    format_latex_booktabs,
    plot_free_energy_diagram,
    plot_surface_charging_overlay,
    solve_microkinetic_network,
)
from chatdft.storage import JobRecord, ProjectStore, SurfaceChargingFit
from chatdft.workflows import (
    GlobalMinimumCampaign,
    compute_constant_potential_delta_g,
    fit_surface_charging_parabola,
    rank_adsorption_group,
    stage_or_submit_adsorption_search,
    stage_or_submit_cineb,
    stage_or_submit_dimer_from_neb,
    stage_or_submit_electronic_batch,
    stage_or_submit_global_ts_search,
    stage_or_submit_molecules,
    stage_or_submit_slab,
    stage_or_submit_surface_charging,
    stage_or_submit_ts_freq,
)


class ChatDFT:
    """Unified personal DFT research assistant for UCLA Hoffman2, HPC Clusters, Cloud SSH, and K8s."""

    def __init__(
        self,
        project: str = "default",
        *,
        connection: Optional[str] = None,
        connections_file: Optional[Path | str] = None,
        projects_root: Optional[Path | str] = None,
    ):
        self.conn_manager = ConnectionManager(connections_file)
        self.connection = connection or self.conn_manager.default_name
        self.store = ProjectStore(project=project, projects_root=projects_root)
        self.archiver = ArchiveManager(store=self.store, conn_manager=self.conn_manager)
        self.advisor = ProjectAdvisor(store=self.store)

    # ── Connection Board ──────────────────────────────────────────────────
    def test_connection(self, connection: Optional[str] = None) -> ConnectionCheck:
        return self.conn_manager.get_backend(connection or self.connection).test_connection()

    def import_connection_config(self, yaml_or_json_text: str, merge: bool = True) -> List[str]:
        return self.conn_manager.import_config_text(yaml_or_json_text, merge=merge)

    # ── 1. Batch Small Molecules + Freq + Gibbs G(T,P) ────────────────────
    def molecules(
        self,
        molecules: Sequence[str | Dict[str, Any]],
        *,
        submit: bool = False,
        temperature_K: float = 298.15,
        pressure_Pa: float = 101325.0,
        encut: int = 400,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> List[JobRecord]:
        return stage_or_submit_molecules(
            molecules,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            temperature_K=temperature_K,
            pressure_Pa=pressure_Pa,
            encut=encut,
            **kwargs,
        )

    # ── 2. Slab Optimization ──────────────────────────────────────────────
    def slab(
        self,
        metal_or_path: str = "Pt",
        *,
        facet: str = "111",
        size: Tuple[int, int, int] = (3, 3, 4),
        vacuum_A: float = 15.0,
        symmetric: bool = False,
        lsol: bool = False,
        submit: bool = False,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> JobRecord:
        return stage_or_submit_slab(
            metal_or_path,
            facet=facet,
            size=size,
            vacuum_A=vacuum_A,
            symmetric=symmetric,
            lsol=lsol,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            **kwargs,
        )

    # ── 3. Batch Adsorption Site Search ───────────────────────────────────
    def adsorption_search(
        self,
        slab_or_metal: Atoms | str,
        adsorbate: str,
        *,
        submit: bool = False,
        lsol: bool = False,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> List[JobRecord]:
        return stage_or_submit_adsorption_search(
            slab_or_metal,
            adsorbate,
            lsol=lsol,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            **kwargs,
        )

    def rank_adsorption(self, group_id: str, **kwargs: Any) -> List[Dict[str, Any]]:
        return rank_adsorption_group(self.store, group_id, **kwargs)

    # ── 4. Global Minimum Engine & Codex / Claude Code Harness ────────────
    def global_min_campaign(self, campaign_id: str, connection: Optional[str] = None) -> GlobalMinimumCampaign:
        return GlobalMinimumCampaign(
            campaign_id=campaign_id,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
        )

    def export_harness(
        self,
        target_dir: Path | str,
        *,
        slab_or_metal: Atoms | str = "Pt",
        facet: str = "111",
        size: Tuple[int, int, int] = (3, 3, 4),
        adsorbate: str = "CO",
        scientific_question: str = "",
        lsol: bool = False,
        encut: int = 400,
        connection: Optional[str] = None,
    ) -> Dict[str, Any]:
        return export_agent_harness(
            target_dir,
            slab_or_metal=slab_or_metal,
            facet=facet,
            size=size,
            adsorbate=adsorbate,
            scientific_question=scientific_question,
            project=self.store.project,
            connection=connection or self.connection,
            lsol=lsol,
            encut=encut,
            conn_manager=self.conn_manager,
        )

    # ── 5. Electrochemistry Surface Charging & G(U) Parabola ──────────────
    def surface_charging(
        self,
        poscar_or_atoms: Atoms | str | Path,
        *,
        label: str = "slab_ads",
        delta_nelects: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
        make_symmetric: bool = False,
        submit: bool = False,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[str, List[JobRecord]]:
        return stage_or_submit_surface_charging(
            poscar_or_atoms,
            label=label,
            delta_nelects=delta_nelects,
            make_symmetric=make_symmetric,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            **kwargs,
        )

    def fit_surface_charging(self, sc_root_or_group: Path | str, **kwargs: Any) -> SurfaceChargingFit:
        return fit_surface_charging_parabola(sc_root_or_group, store=self.store, **kwargs)

    def constant_potential_delta_g(
        self,
        fit_ads: SurfaceChargingFit,
        fit_slab: SurfaceChargingFit,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return compute_constant_potential_delta_g(fit_ads, fit_slab, **kwargs)

    # ── 6. Global Transition State Search (CI-NEB -> Dimer -> TS Freq) ────
    def cineb(
        self,
        initial_state: Atoms | str | Path,
        final_state: Atoms | str | Path,
        *,
        reaction_label: str = "IS_to_FS",
        n_images: int = 5,
        submit: bool = False,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> JobRecord:
        return stage_or_submit_cineb(
            initial_state,
            final_state,
            reaction_label=reaction_label,
            n_images=n_images,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            **kwargs,
        )

    def global_ts_search(self, pathway_candidates: Sequence[Dict[str, Any]], **kwargs: Any) -> List[JobRecord]:
        conn = kwargs.pop("connection", None) or self.connection
        return stage_or_submit_global_ts_search(
            pathway_candidates,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=conn,
            **kwargs,
        )

    def dimer_from_neb(self, neb_job_id_or_dir: str | Path, *, submit: bool = False, **kwargs: Any) -> JobRecord:
        conn = kwargs.pop("connection", None) or self.connection
        return stage_or_submit_dimer_from_neb(
            neb_job_id_or_dir,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=conn,
            submit=submit,
            **kwargs,
        )

    def ts_freq(self, ts_job_id_or_dir: str | Path, *, submit: bool = False, **kwargs: Any) -> JobRecord:
        conn = kwargs.pop("connection", None) or self.connection
        return stage_or_submit_ts_freq(
            ts_job_id_or_dir,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=conn,
            submit=submit,
            **kwargs,
        )

    # ── 7. Batch Electronic Structure (Bader / PDOS / COHP / WF / ELF) ────
    def electronic_batch(
        self,
        targets: Sequence[Atoms | str | Path | JobRecord],
        *,
        calc_types: Sequence[str] = ("bader",),
        submit: bool = False,
        connection: Optional[str] = None,
        **kwargs: Any,
    ) -> List[JobRecord]:
        return stage_or_submit_electronic_batch(
            targets,
            calc_types=calc_types,
            store=self.store,
            conn_manager=self.conn_manager,
            connection=connection or self.connection,
            submit=submit,
            **kwargs,
        )

    # ── 8. Compact Cluster Sync & Remote Tree Archiving ───────────────────
    def sync(self, connection: Optional[str] = None, compress_outcar: bool = True) -> Dict[str, Any]:
        return self.archiver.sync_project_jobs(connection=connection, compress_outcar=compress_outcar)

    def import_remote(self, remote_root: str, connection: Optional[str] = None) -> Dict[str, Any]:
        return self.archiver.import_remote_tree(remote_root, connection=connection or self.connection)

    # ── 9. Real-Time Project State & Next-Step Advisor ────────────────────
    def advise(self) -> Dict[str, Any]:
        return self.advisor.generate_guidance()

    # ── 10. Post-Processing & Export ──────────────────────────────────────
    def che_pathway(self, states: Sequence[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        return evaluate_che_pathway(states, **kwargs)

    def microkinetics(self, elementary_steps: Sequence[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        return solve_microkinetic_network(elementary_steps, **kwargs)

    def plot_fed(self, series_list: Sequence[Dict[str, Any]], out_path: Path | str, **kwargs: Any) -> Path:
        return plot_free_energy_diagram(series_list, out_path, **kwargs)

    def plot_sc(self, fits: Sequence[SurfaceChargingFit], out_path: Path | str, **kwargs: Any) -> Path:
        return plot_surface_charging_overlay(fits, out_path, **kwargs)

    def export_excel(self, out_path: Optional[Path | str] = None) -> Path:
        return export_project_excel(self.store, out_path=out_path)

    @staticmethod
    def format_latex(rows: Sequence[Dict[str, Any]], columns: Sequence[str], **kwargs: Any) -> str:
        return format_latex_booktabs(rows, columns, **kwargs)

    # ── 11. Hoffman2 GPU-Trained ML Surrogates & Intent Parser ────────────
    @staticmethod
    def predict_adsorption(
        slab_or_atoms: Atoms | Path | str,
        adsorbate: str = "*CO",
        *,
        facet: str = "111",
        device: str = "cpu",
    ) -> Dict[str, Any]:
        return predict_adsorption_energy(slab_or_atoms, adsorbate=adsorbate, facet=facet, device=device)

    @staticmethod
    def predict_surface_charging(
        slab_or_atoms: Atoms | Path | str,
        *,
        adsorbate: str = "clean",
        facet: str = "111",
        coverage_ml: float = 0.0,
        ionic_strength_M: float = 0.1,
    ) -> Dict[str, Any]:
        return predict_surface_charging_params(
            slab_or_atoms,
            adsorbate=adsorbate,
            facet=facet,
            coverage_ml=coverage_ml,
            ionic_strength_M=ionic_strength_M,
        )

    @staticmethod
    def score_hypothesis(
        hypothesis: str,
        intermediates: Sequence[str],
        dG_profile: Sequence[float],
        *,
        is_electrochemical: bool = True,
    ) -> Dict[str, Any]:
        return score_hypothesis_alignment(
            hypothesis,
            intermediates,
            dG_profile,
            is_electrochemical=is_electrochemical,
        )

    @staticmethod
    def diagnose_scf(
        de_or_path: Sequence[float] | Path | str,
        *,
        nelm: int = 60,
        ediff: float = 1e-5,
    ) -> Dict[str, Any]:
        return diagnose_scf_trajectory(de_or_path, nelm=nelm, ediff=ediff)

    @staticmethod
    def parse_intent(query: str, *, mode: str = "auto") -> Dict[str, Any]:
        return parse_intent_query(query, mode=mode)

    @staticmethod
    def ml_benchmarks() -> Dict[str, Any]:
        return load_training_benchmarks()
