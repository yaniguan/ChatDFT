"""Embedded SQLite + JSON manifest ProjectStore (zero external DB server required)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from chatdft.config import DEFAULT_PROJECTS_ROOT
from chatdft.storage.models import JobRecord, SurfaceChargingFit, utc_now_iso


class ProjectStore:
    """Thread-safe local SQLite + filesystem project store."""

    def __init__(self, project: str = "default", projects_root: Optional[Path | str] = None):
        self.project = self._safe_name(project)
        env_root = os.getenv("CHATDFT_PROJECTS_ROOT")
        self.projects_root = Path(projects_root or env_root or DEFAULT_PROJECTS_ROOT).expanduser().resolve()
        self.project_dir = self.projects_root / self.project
        self.jobs_root = self.project_dir / "jobs"
        self.plots_root = self.project_dir / "plots"
        self.exports_root = self.project_dir / "exports"
        self.db_path = self.project_dir / "project.sqlite"
        self.manifest_path = self.project_dir / "manifest.json"

        for d in (self.project_dir, self.jobs_root, self.plots_root, self.exports_root):
            d.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @staticmethod
    def _safe_name(name: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in (name or "default").strip())
        return cleaned.strip("_") or "default"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    workflow TEXT NOT NULL,
                    calc_type TEXT NOT NULL,
                    species TEXT DEFAULT '',
                    surface TEXT DEFAULT '',
                    group_id TEXT DEFAULT '',
                    connection TEXT DEFAULT '',
                    scheduler_job_id TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    energy_eV REAL,
                    gibbs_eV REAL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_workflow ON jobs(workflow);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
                CREATE INDEX IF NOT EXISTS idx_jobs_group ON jobs(group_id);

                CREATE TABLE IF NOT EXISTS sc_fits (
                    group_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    label TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS project_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    def job_dir(self, workflow: str, job_id: str) -> Path:
        d = self.jobs_root / self._safe_name(workflow) / self._safe_name(job_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def upsert_job(self, job: JobRecord, refresh_manifest: bool = True) -> JobRecord:
        job.project = self.project
        job.updated_at = utc_now_iso()
        payload = job.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, project, workflow, calc_type, species, surface, group_id,
                    connection, scheduler_job_id, status, energy_eV, gibbs_eV, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    workflow=excluded.workflow,
                    calc_type=excluded.calc_type,
                    species=excluded.species,
                    surface=excluded.surface,
                    group_id=excluded.group_id,
                    connection=excluded.connection,
                    scheduler_job_id=excluded.scheduler_job_id,
                    status=excluded.status,
                    energy_eV=excluded.energy_eV,
                    gibbs_eV=excluded.gibbs_eV,
                    updated_at=excluded.updated_at,
                    payload_json=excluded.payload_json
                """,
                (
                    job.job_id,
                    job.project,
                    job.workflow,
                    job.calc_type,
                    job.species,
                    job.surface,
                    job.group_id,
                    job.connection,
                    job.scheduler_job_id,
                    job.status,
                    job.energy_eV,
                    job.gibbs_eV,
                    job.updated_at,
                    payload,
                ),
            )
        if refresh_manifest:
            self.write_manifest()
        return job

    def upsert_jobs(self, jobs: List[JobRecord]) -> None:
        for job in jobs:
            self.upsert_job(job, refresh_manifest=False)
        self.write_manifest()

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        return JobRecord.model_validate_json(row["payload_json"])

    def list_jobs(
        self,
        workflow: Optional[str] = None,
        status: Optional[str] = None,
        group_id: Optional[str] = None,
    ) -> List[JobRecord]:
        clauses = ["project = ?"]
        params: List[Any] = [self.project]
        if workflow:
            clauses.append("workflow = ?")
            params.append(workflow)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if group_id:
            clauses.append("group_id = ?")
            params.append(group_id)
        sql = f"SELECT payload_json FROM jobs WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC, job_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [JobRecord.model_validate_json(r["payload_json"]) for r in rows]

    def delete_job(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        self.write_manifest()

    def save_sc_fit(self, fit: SurfaceChargingFit) -> SurfaceChargingFit:
        fit.project = self.project
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sc_fits (group_id, project, label, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(group_id) DO UPDATE SET
                    label=excluded.label,
                    updated_at=excluded.updated_at,
                    payload_json=excluded.payload_json
                """,
                (fit.group_id, fit.project, fit.label, utc_now_iso(), fit.model_dump_json()),
            )
        self.write_manifest()
        return fit

    def get_sc_fit(self, group_id: str) -> Optional[SurfaceChargingFit]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM sc_fits WHERE group_id = ?", (group_id,)).fetchone()
        if not row:
            return None
        return SurfaceChargingFit.model_validate_json(row["payload_json"])

    def list_sc_fits(self) -> List[SurfaceChargingFit]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM sc_fits WHERE project = ? ORDER BY updated_at DESC",
                (self.project,),
            ).fetchall()
        return [SurfaceChargingFit.model_validate_json(r["payload_json"]) for r in rows]

    def set_meta(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO project_meta (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json
                """,
                (key, json.dumps(value)),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value_json FROM project_meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default

    def summary_counts(self) -> Dict[str, Any]:
        jobs = self.list_jobs()
        by_status: Dict[str, int] = {}
        by_workflow: Dict[str, int] = {}
        for j in jobs:
            by_status[j.status] = by_status.get(j.status, 0) + 1
            by_workflow[j.workflow] = by_workflow.get(j.workflow, 0) + 1
        return {
            "project": self.project,
            "project_dir": str(self.project_dir),
            "total_jobs": len(jobs),
            "by_status": by_status,
            "by_workflow": by_workflow,
            "sc_parabolas": len(self.list_sc_fits()),
        }

    def write_manifest(self) -> Path:
        jobs = self.list_jobs()
        manifest = {
            "project": self.project,
            "updated_at": utc_now_iso(),
            "counts": self.summary_counts(),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "workflow": j.workflow,
                    "calc_type": j.calc_type,
                    "species": j.species,
                    "surface": j.surface,
                    "group_id": j.group_id,
                    "status": j.status,
                    "scheduler_job_id": j.scheduler_job_id,
                    "energy_eV": j.energy_eV,
                    "gibbs_eV": j.gibbs_eV,
                    "max_force_eV_A": j.max_force_eV_A,
                    "local_dir": j.local_dir,
                    "remote_dir": j.remote_dir,
                }
                for j in jobs
            ],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.manifest_path

    @classmethod
    def list_projects(cls, projects_root: Optional[Path | str] = None) -> List[str]:
        root = Path(projects_root or DEFAULT_PROJECTS_ROOT).expanduser().resolve()
        if not root.exists():
            return ["default"]
        names = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "project.sqlite").exists())
        return names or ["default"]
