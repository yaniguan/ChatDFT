"""Cloud SSH Backend (AWS EC2 / GCP / Lambda / Bastion VMs, bare-metal or Docker/Apptainer)."""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from chatdft.backends.base import (
    HEAVY_SCRATCH_EXCLUDES,
    ComputeBackend,
    ConnectionCheck,
    PollResult,
    SubmissionResult,
)
from chatdft.backends.ssh_transport import SSHTransport
from chatdft.config import ConnectionProfile
from chatdft.storage.models import JobRecord


class CloudBackend(ComputeBackend):
    """Direct SSH Cloud VM runner using background process daemonization + PID/exit sentinels."""

    def __init__(self, profile: ConnectionProfile):
        super().__init__(profile)
        self.ssh = SSHTransport(profile)

    def remote_job_dir(self, remote_rel_path: str) -> str:
        base = self.profile.remote_base.rstrip("/")
        rel = remote_rel_path.replace("\\", "/").lstrip("/")
        return posixpath.join(base, rel)

    def test_connection(self) -> ConnectionCheck:
        t0 = time.perf_counter()
        probe = (
            f"echo HOST=$(hostname); "
            f"mkdir -p {shlex.quote(self.profile.remote_base)} && echo WORKDIR_OK=1 || echo WORKDIR_OK=0; "
            f"which {shlex.quote(self.profile.vasp_bin)} >/dev/null 2>&1 && echo VASP_OK=1 || ([ -x {shlex.quote(self.profile.vasp_bin)} ] && echo VASP_OK=1 || echo VASP_OK=0); "
            f"[ -d {shlex.quote(self.profile.vasp_pp_path)} ] && echo POTCAR_OK=1 || echo POTCAR_OK=0"
        )
        try:
            rc, out, err = self.ssh.run_text(probe, timeout=15)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if rc != 0:
                return ConnectionCheck(
                    ok=False,
                    connection=self.profile.name,
                    backend_type="cloud",
                    latency_ms=elapsed,
                    error=err.strip() or f"SSH exit {rc}",
                )
            kv = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
            return ConnectionCheck(
                ok=True,
                connection=self.profile.name,
                backend_type="cloud/ssh",
                latency_ms=elapsed,
                scheduler_info=self.profile.container_runtime or "nohup-daemon",
                vasp_ok=kv.get("VASP_OK") == "1",
                potcar_ok=kv.get("POTCAR_OK") == "1",
                details={"remote_host": kv.get("HOST", self.profile.host), "remote_base": self.profile.remote_base},
            )
        except Exception as exc:
            return ConnectionCheck(
                ok=False,
                connection=self.profile.name,
                backend_type="cloud",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                error=str(exc),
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
        p = self.profile
        slots = int(ntasks or p.ntasks or 8)
        lines = [
            "#!/bin/bash",
            f"# Cloud SSH Job: {re.sub(r'[^A-Za-z0-9._-]+', '_', job_name)}",
            'echo "{\\"pid\\": $$, \\"host\\": \\"$(hostname)\\", \\"started_at\\": \\"$(date -Iseconds)\\"}" > _chatdft_started.json',
            "_chatdft_on_exit() {",
            "  local rc=$?",
            '  echo "{\\"exit_code\\": ${rc}, \\"finished_at\\": \\"$(date -Iseconds)\\"}" > _chatdft_exit.json',
            "}",
            "trap _chatdft_on_exit EXIT",
        ]
        if p.conda_env:
            lines.append(f'export PATH="{p.conda_env}/bin:${{PATH}}"')
            lines.append(f'export PYTHONPATH="{p.conda_env}:${{PYTHONPATH:-}}"')
        if p.vasp_pp_path:
            lines.append(f'export VASP_PP_PATH="{p.vasp_pp_path}"')
        for k, v in p.env_vars.items():
            lines.append(f'export {k}="{v}"')
        lines.extend(
            [
                f'export CHATDFT_MPIRUN="mpirun -np {slots}"',
                f'export VASP_COMMAND="mpirun -np {slots} {p.vasp_bin}"',
                'export ASE_VASP_COMMAND="${VASP_COMMAND}"',
                "set -e",
            ]
        )
        if p.container_runtime in ("docker", "podman") and p.container_image:
            inner = " && ".join(run_commands)
            lines.append(
                f'{p.container_runtime} run --rm -v "$(pwd):/work" -w /work {p.container_image} bash -lc {shlex.quote(inner)}'
            )
        elif p.container_runtime in ("apptainer", "singularity") and p.container_image:
            inner = " && ".join(run_commands)
            lines.append(f"{p.container_runtime} exec {p.container_image} bash -lc {shlex.quote(inner)}")
        else:
            lines.extend(run_commands)
        return "\n".join(lines) + "\n"

    def submit_job(
        self,
        local_dir: Path,
        remote_rel_path: str,
        script_filename: str = "job.sh",
    ) -> SubmissionResult:
        remote_dir = self.remote_job_dir(remote_rel_path)
        try:
            self.ssh.upload_directory(local_dir, remote_dir)
            cmd = (
                f"cd {shlex.quote(remote_dir)} && rm -f _chatdft_exit.json && "
                f"nohup bash {shlex.quote(script_filename)} > cloud_job.log 2> cloud_job.err < /dev/null & "
                f"pid=$!; echo $pid > _chatdft_pid; echo PID=$pid"
            )
            rc, out, err = self.ssh.run_text(cmd, timeout=20)
            if rc != 0:
                return SubmissionResult(ok=False, remote_dir=remote_dir, error=err.strip() or out.strip())
            m = re.search(r"PID=(\d+)", out)
            pid = m.group(1) if m else out.strip()
            return SubmissionResult(
                ok=True,
                scheduler_job_id=pid,
                remote_dir=remote_dir,
                script_path=str(local_dir / script_filename),
                raw_output=out.strip(),
            )
        except Exception as exc:
            return SubmissionResult(ok=False, remote_dir=remote_dir, error=str(exc))

    def poll_jobs(self, jobs: Sequence[JobRecord]) -> Dict[str, PollResult]:
        if not jobs:
            return {}
        specs = [{"job_id": j.job_id, "pid": j.scheduler_job_id, "remote_dir": j.remote_dir} for j in jobs]
        py_cmd = f"""
import json, os
specs = json.loads({json.dumps(specs)!r})
out = {{}}
for s in specs:
    jid, pid, rdir = s["job_id"], str(s["pid"] or ""), s["remote_dir"]
    ef = os.path.join(rdir, "_chatdft_exit.json")
    if os.path.isfile(ef):
        rc = json.load(open(ef)).get("exit_code", 1)
        out[jid] = {{"status": "completed" if rc == 0 else "failed", "exit_code": rc, "detail": f"Exit {{rc}}"}}
    elif pid.isdigit() and os.path.exists(f"/proc/{{pid}}"):
        out[jid] = {{"status": "running", "exit_code": None, "detail": f"PID {{pid}} active"}}
    else:
        out[jid] = {{"status": "failed", "exit_code": None, "detail": "Process not running"}}
print("CHATDFT_CLOUD_POLL:" + json.dumps(out))
"""
        _, out_txt, _ = self.ssh.run_text(f"python3 -c {shlex.quote(py_cmd)}", timeout=30)
        parsed = {}
        for line in out_txt.splitlines():
            if line.startswith("CHATDFT_CLOUD_POLL:"):
                parsed = json.loads(line[len("CHATDFT_CLOUD_POLL:") :])
        res: Dict[str, PollResult] = {}
        for j in jobs:
            info = parsed.get(j.job_id, {"status": j.status, "detail": "Unreachable"})
            res[j.job_id] = PollResult(
                job_id=j.job_id,
                scheduler_job_id=j.scheduler_job_id,
                status=info["status"],
                exit_code=info.get("exit_code"),
                detail=info.get("detail", ""),
            )
        return res

    def cancel_job(self, job: JobRecord) -> bool:
        if not job.scheduler_job_id:
            return False
        rc, _, _ = self.ssh.run_text(f"kill -TERM {shlex.quote(job.scheduler_job_id)} 2>/dev/null || true")
        return rc == 0

    def fetch_compact_outputs(
        self,
        remote_dir: str,
        local_out_dir: Path,
        include_doscar: bool = False,
    ) -> List[Path]:
        excludes = list(HEAVY_SCRATCH_EXCLUDES)
        if not include_doscar:
            excludes.extend(["DOSCAR", "vasprun.xml"])
        return self.ssh.download_tar_stream(remote_dir, local_out_dir, exclude_patterns=excludes)
