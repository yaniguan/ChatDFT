"""Local Staging & Offline Sandbox Backend (instant staging + optional ASE EMT relaxation)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from chatdft.backends.base import ComputeBackend, ConnectionCheck, PollResult, SubmissionResult
from chatdft.config import REPO_ROOT
from chatdft.storage.models import JobRecord


class LocalBackend(ComputeBackend):
    """Stages jobs locally for inspection, offline testing, or local harness dry-runs."""

    def _base_dir(self) -> Path:
        p = Path(self.profile.work_base)
        return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()

    def test_connection(self) -> ConnectionCheck:
        base = self._base_dir()
        base.mkdir(parents=True, exist_ok=True)
        return ConnectionCheck(
            ok=True,
            connection=self.profile.name,
            backend_type="local",
            latency_ms=0.1,
            scheduler_info="local-staging",
            vasp_ok=False,
            potcar_ok=False,
            details={"work_base": str(base), "execute_emt": self.profile.execute_emt},
        )

    def render_job_script(
        self,
        *,
        job_name: str,
        run_commands: Sequence[str],
        ntasks: Optional[int] = None,
        walltime: Optional[str] = None,
        highp: Optional[bool] = None,
        exclusive: Optional[bool] = None,
    ) -> str:
        lines = [
            "#!/bin/bash",
            f"# Local Staged Job: {job_name}",
            "set -e",
        ]
        lines.extend(run_commands)
        return "\n".join(lines) + "\n"

    def submit_job(
        self,
        local_dir: Path,
        remote_rel_path: str,
        script_filename: str = "job.sh",
    ) -> SubmissionResult:
        dest = self._base_dir() / remote_rel_path.replace("\\", "/").lstrip("/")
        dest.mkdir(parents=True, exist_ok=True)
        if dest.resolve() != local_dir.resolve():
            shutil.copytree(local_dir, dest, dirs_exist_ok=True)
        return SubmissionResult(
            ok=True,
            scheduler_job_id=f"local-{local_dir.name}",
            remote_dir=str(dest),
            script_path=str(local_dir / script_filename),
            raw_output=f"Staged locally at {dest}",
        )

    def poll_jobs(self, jobs: Sequence[JobRecord]) -> Dict[str, PollResult]:
        out: Dict[str, PollResult] = {}
        for j in jobs:
            rdir = Path(j.remote_dir) if j.remote_dir else Path(j.local_dir)
            has_outcar = (rdir / "OUTCAR").exists() or any(rdir.glob("*/OUTCAR"))
            st = "completed" if has_outcar else j.status
            out[j.job_id] = PollResult(
                job_id=j.job_id,
                scheduler_job_id=j.scheduler_job_id,
                status=st,
                exit_code=0 if has_outcar else None,
                detail="Local staging",
            )
        return out

    def cancel_job(self, job: JobRecord) -> bool:
        return True

    def fetch_compact_outputs(
        self,
        remote_dir: str,
        local_out_dir: Path,
        include_doscar: bool = False,
    ) -> List[Path]:
        src = Path(remote_dir)
        if not src.exists():
            return []
        local_out_dir.mkdir(parents=True, exist_ok=True)
        copied: List[Path] = []
        if src.resolve() != local_out_dir.resolve():
            for item in src.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(src)
                    dst = local_out_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dst)
                    copied.append(dst)
        return copied
