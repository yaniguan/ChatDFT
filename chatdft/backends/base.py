"""Abstract base interface and result types for pluggable compute backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from chatdft.config import ConnectionProfile
from chatdft.storage.models import JobRecord, JobState


@dataclass
class ConnectionCheck:
    ok: bool
    connection: str
    backend_type: str
    latency_ms: float = 0.0
    scheduler_info: str = ""
    vasp_ok: bool = False
    potcar_ok: bool = False
    bader_ok: bool = False
    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class SubmissionResult:
    ok: bool
    scheduler_job_id: str = ""
    remote_dir: str = ""
    script_path: str = ""
    raw_output: str = ""
    error: str = ""


@dataclass
class PollResult:
    job_id: str
    scheduler_job_id: str
    status: JobState
    exit_code: Optional[int] = None
    queue_state: str = ""
    detail: str = ""


# Heavy VASP scratch files NEVER pulled during compact sync/archiving by default
HEAVY_SCRATCH_EXCLUDES: Tuple[str, ...] = (
    "WAVECAR",
    "WAVECAR*",
    "CHGCAR",
    "CHGCAR_sum",
    "CHG",
    "AECCAR0",
    "AECCAR1",
    "AECCAR2",
    "PROCAR",
    "LOCPOT",
    "ELFCAR",
    "PARCHG*",
    "vaspout.h5",
    "core.*",
)


class ComputeBackend(ABC):
    """Unified interface across HPC Clusters (Hoffman2 UGE / SLURM / PBS), Cloud SSH, K8s, and Local."""

    def __init__(self, profile: ConnectionProfile):
        self.profile = profile

    @abstractmethod
    def test_connection(self) -> ConnectionCheck:
        """Probe connectivity, scheduler availability, and VASP/POTCAR binaries."""

    @abstractmethod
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
        """Render scheduler/cloud/k8s entrypoint script with exit-status sentinel trap."""

    @abstractmethod
    def submit_job(
        self,
        local_dir: Path,
        remote_rel_path: str,
        script_filename: str = "job.sh",
    ) -> SubmissionResult:
        """Upload local_dir (LF-normalized) and submit to target backend."""

    @abstractmethod
    def poll_jobs(self, jobs: Sequence[JobRecord]) -> Dict[str, PollResult]:
        """Batch-poll status of multiple jobs in minimal roundtrips."""

    @abstractmethod
    def cancel_job(self, job: JobRecord) -> bool:
        """Cancel a queued or running job."""

    @abstractmethod
    def fetch_compact_outputs(
        self,
        remote_dir: str,
        local_out_dir: Path,
        include_doscar: bool = False,
    ) -> List[Path]:
        """Download compact calculation outputs while skipping giant WAVECAR/CHGCAR/AECCAR cubes."""
