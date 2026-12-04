"""HPC Cluster Backend supporting UCLA Hoffman2 (UGE/SGE), SLURM, and PBS/Torque."""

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


class ClusterBackend(ComputeBackend):
    """Unified HPC cluster runner for UGE/SGE (Hoffman2), SLURM, and PBS."""

    def __init__(self, profile: ConnectionProfile):
        super().__init__(profile)
        self.ssh = SSHTransport(profile)

    def remote_job_dir(self, remote_rel_path: str) -> str:
        base = self.profile.remote_base.rstrip("/")
        rel = remote_rel_path.replace("\\", "/").lstrip("/")
        return posixpath.join(base, rel)

    def test_connection(self) -> ConnectionCheck:
        t0 = time.perf_counter()
        sched = self.profile.scheduler.lower()
        sched_bin = "qstat" if sched in ("uge", "sge", "pbs") else "squeue"
        probe_script = (
            f"echo HOST=$(hostname); "
            f"which {sched_bin} 2>/dev/null || true; "
            f"[ -x {shlex.quote(self.profile.vasp_bin)} ] && echo VASP_OK=1 || (which {shlex.quote(self.profile.vasp_bin)} >/dev/null 2>&1 && echo VASP_OK=1 || echo VASP_OK=0); "
            f"[ -d {shlex.quote(self.profile.vasp_pp_path)} ] && echo POTCAR_OK=1 || echo POTCAR_OK=0; "
            f"[ -x {shlex.quote(self.profile.bader_bin)} ] && echo BADER_OK=1 || (which {shlex.quote(self.profile.bader_bin)} >/dev/null 2>&1 && echo BADER_OK=1 || echo BADER_OK=0); "
            f"mkdir -p {shlex.quote(self.profile.remote_base)} && echo SCRATCH_OK=1 || echo SCRATCH_OK=0"
        )
        try:
            rc, out, err = self.ssh.run_text(probe_script, timeout=20)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if rc != 0:
                return ConnectionCheck(
                    ok=False,
                    connection=self.profile.name,
                    backend_type=self.profile.type,
                    latency_ms=elapsed,
                    error=err.strip() or f"SSH exited with code {rc}",
                )
            kv = {}
            sched_path = ""
            for line in out.splitlines():
                line = line.strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    kv[k] = v
                elif line.startswith("/"):
                    sched_path = line
            return ConnectionCheck(
                ok=True,
                connection=self.profile.name,
                backend_type=f"cluster/{sched}",
                latency_ms=elapsed,
                scheduler_info=sched_path or sched,
                vasp_ok=kv.get("VASP_OK") == "1",
                potcar_ok=kv.get("POTCAR_OK") == "1",
                bader_ok=kv.get("BADER_OK") == "1",
                details={
                    "remote_host": kv.get("HOST", self.profile.host),
                    "remote_base": self.profile.remote_base,
                    "scratch_writable": kv.get("SCRATCH_OK") == "1",
                    "vasp_bin": self.profile.vasp_bin,
                    "vasp_pp_path": self.profile.vasp_pp_path,
                },
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return ConnectionCheck(
                ok=False,
                connection=self.profile.name,
                backend_type=self.profile.type,
                latency_ms=elapsed,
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
        sched = p.scheduler.lower()
        slots = int(ntasks or p.ntasks or 32)
        wt = walltime or p.walltime or "24:00:00"
        use_highp = p.highp if highp is None else highp
        use_excl = p.exclusive if exclusive is None else exclusive
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", job_name)[:48] or "chatdft"

        lines: List[str] = []
        if sched in ("uge", "sge"):
            res_parts = [f"h_data={p.h_data or '4G'}", f"h_vmem={p.h_vmem or '16G'}", f"h_rt={wt}"]
            if use_highp:
                res_parts.append("highp")
            if use_excl:
                res_parts.append("exclusive")
            lines.extend(
                [
                    "#!/bin/bash -f",
                    f"#$ -N {safe_name}",
                    "#$ -cwd",
                    "#$ -o $JOB_ID.log",
                    "#$ -e $JOB_ID.err",
                    f"#$ -pe {p.pe or 'dc*'} {slots}",
                    f"#$ -l {','.join(res_parts)}",
                ]
            )
            np_var = "${NSLOTS:-" + str(slots) + "}"
            jid_var = "${JOB_ID:-local}"
        elif sched == "slurm":
            lines.extend(
                [
                    "#!/bin/bash",
                    f"#SBATCH --job-name={safe_name}",
                    f"#SBATCH --nodes={p.nodes or 1}",
                    f"#SBATCH --ntasks={slots}",
                    f"#SBATCH --time={wt}",
                    "#SBATCH --output=%j.log",
                    "#SBATCH --error=%j.err",
                ]
            )
            if p.cpus_per_task and p.cpus_per_task > 1:
                lines.append(f"#SBATCH --cpus-per-task={p.cpus_per_task}")
            if p.account:
                lines.append(f"#SBATCH --account={p.account}")
            if p.partition:
                lines.append(f"#SBATCH --partition={p.partition}")
            if p.qos:
                lines.append(f"#SBATCH --qos={p.qos}")
            if p.gres:
                lines.append(f"#SBATCH --gres={p.gres}")
            if p.constraint:
                lines.append(f"#SBATCH --constraint={p.constraint}")
            if p.mem:
                lines.append(f"#SBATCH --mem={p.mem}")
            elif p.mem_per_cpu:
                lines.append(f"#SBATCH --mem-per-cpu={p.mem_per_cpu}")
            np_var = "${SLURM_NTASKS:-" + str(slots) + "}"
            jid_var = "${SLURM_JOB_ID:-local}"
        else:  # PBS / Torque
            lines.extend(
                [
                    "#!/bin/bash",
                    f"#PBS -N {safe_name}",
                    f"#PBS -l nodes={p.nodes or 1}:ppn={slots}",
                    f"#PBS -l walltime={wt}",
                    "#PBS -j oe",
                ]
            )
            if p.account:
                lines.append(f"#PBS -A {p.account}")
            lines.append('cd "${PBS_O_WORKDIR:-.}"')
            np_var = str(slots)
            jid_var = "${PBS_JOBID:-local}"

        lines.extend(
            [
                "",
                "ulimit -c 0 || true",
                "ulimit -s unlimited || true",
                "",
                "# Record start sentinel & guarantee exit-code capture on termination",
                f'echo "{{\\"job_id\\": \\"{jid_var}\\", \\"host\\": \\"$(hostname)\\", \\"started_at\\": \\"$(date -Iseconds)\\"}}" > _chatdft_started.json',
                "_chatdft_on_exit() {",
                "  local rc=$?",
                '  echo "{\\"exit_code\\": ${rc}, \\"finished_at\\": \\"$(date -Iseconds)\\", \\"host\\": \\"$(hostname)\\"}" > _chatdft_exit.json',
                "}",
                "trap _chatdft_on_exit EXIT",
                "",
            ]
        )

        if p.modules_init:
            lines.append(f'if [ -f "{p.modules_init}" ]; then source "{p.modules_init}"; fi')
        for mod in p.modules:
            lines.append(f"module add {mod} 2>/dev/null || module load {mod}")

        if p.conda_env:
            lines.append(f'export PYTHONPATH="{p.conda_env}:${{PYTHONPATH:-}}"')
            lines.append(f'export PATH="{p.conda_env}/bin:${{PATH}}"')
        if p.vasp_pp_path:
            lines.append(f'export VASP_PP_PATH="{p.vasp_pp_path}"')

        for k, v in p.env_vars.items():
            lines.append(f'export {k}="{v}"')

        lines.extend(
            [
                f'export CHATDFT_MPIRUN="mpirun -np {np_var}"',
                f'export VASP_COMMAND="mpirun -np {np_var} {p.vasp_bin}"',
                'export ASE_VASP_COMMAND="${VASP_COMMAND}"',
                f'export BADER_BIN="{p.bader_bin}"',
                f'export CHGSUM_BIN="{p.chgsum_bin}"',
                f'export LOBSTER_BIN="{p.lobster_bin}"',
                "",
                "set -e",
            ]
        )
        lines.extend(run_commands)
        lines.extend(
            [
                "",
                'echo "run complete (exit=0) on $(hostname): $(date) $(pwd)" >> ~/job.log || true',
                "",
            ]
        )
        return "\n".join(lines)

    def submit_job(
        self,
        local_dir: Path,
        remote_rel_path: str,
        script_filename: str = "job.sh",
    ) -> SubmissionResult:
        remote_dir = self.remote_job_dir(remote_rel_path)
        try:
            self.ssh.upload_directory(local_dir, remote_dir)
            sched = self.profile.scheduler.lower()
            sub_bin = "sbatch" if sched == "slurm" else "qsub"
            cmd = f"cd {shlex.quote(remote_dir)} && rm -f _chatdft_exit.json && {sub_bin} {shlex.quote(script_filename)}"
            rc, out, err = self.ssh.run_text(cmd, timeout=30)
            if rc != 0:
                return SubmissionResult(
                    ok=False,
                    remote_dir=remote_dir,
                    script_path=str(local_dir / script_filename),
                    raw_output=out,
                    error=err.strip() or out.strip(),
                )
            # Parse scheduler job ID:
            # UGE/SGE: 'Your job 1234567 ("name") has been submitted'
            # SLURM:   'Submitted batch job 1234567'
            # PBS:     '1234567.server'
            m = re.search(r"(?:Your job|Submitted batch job)\s+(\d+)", out) or re.search(r"(\d+)", out)
            sched_id = m.group(1) if m else out.strip()
            return SubmissionResult(
                ok=True,
                scheduler_job_id=sched_id,
                remote_dir=remote_dir,
                script_path=str(local_dir / script_filename),
                raw_output=out.strip(),
            )
        except Exception as exc:
            return SubmissionResult(
                ok=False,
                remote_dir=remote_dir,
                script_path=str(local_dir / script_filename),
                error=str(exc),
            )

    def poll_jobs(self, jobs: Sequence[JobRecord]) -> Dict[str, PollResult]:
        """Batch-poll all jobs in ONE single SSH invocation (queue + exit sentinels + OUTCAR check)."""
        if not jobs:
            return {}
        sched = self.profile.scheduler.lower()
        user_arg = shlex.quote(self.profile.user) if self.profile.user else "$(whoami)"
        if sched in ("uge", "sge"):
            q_cmd = f"qstat -u {user_arg} 2>/dev/null || true"
        elif sched == "slurm":
            q_cmd = f"squeue -u {user_arg} -h -o '%i|%T' 2>/dev/null || true"
        else:
            q_cmd = f"qstat -u {user_arg} 2>/dev/null || true"

        # Build remote batch inspector in Python so N jobs take 1 SSH roundtrip
        job_specs = [
            {
                "job_id": j.job_id,
                "sched_id": str(j.scheduler_job_id or ""),
                "remote_dir": j.remote_dir,
            }
            for j in jobs
        ]
        spec_json = json.dumps(job_specs)
        py_inspector = f"""
import glob, json, os, subprocess

sched = {sched!r}
specs = json.loads({spec_json!r})
q_out = subprocess.run({q_cmd!r}, shell=True, capture_output=True, text=True).stdout

queue_map = {{}}
for line in q_out.splitlines():
    line = line.strip()
    if not line or line.startswith(("job-ID", "---", "Job ID", "Req")):
        continue
    if sched == "slurm" and "|" in line:
        jid, st = line.split("|", 1)
        queue_map[jid.strip()] = st.strip()
    else:
        parts = line.split()
        if parts and parts[0].split(".")[0].isdigit():
            jid = parts[0].split(".")[0]
            st = parts[4] if len(parts) >= 5 else "r"
            queue_map[jid] = st

results = {{}}
for sp in specs:
    jid = sp["job_id"]
    sid = sp["sched_id"].split(".")[0]
    rdir = sp["remote_dir"]
    if sid and sid in queue_map:
        qst = queue_map[sid]
        ql = qst.lower()
        if "e" in ql and sched in ("uge", "sge"):
            st = "error_queued"
        elif ql in ("qw", "hqw", "q", "h", "pending", "pd"):
            st = "queued"
        else:
            st = "running"
        results[jid] = {{"status": st, "queue_state": qst, "exit_code": None, "detail": f"In queue ({{qst}})"}}
        continue

    if not rdir or not os.path.isdir(rdir):
        results[jid] = {{"status": "failed", "queue_state": "", "exit_code": None, "detail": "Remote directory missing"}}
        continue

    exit_file = os.path.join(rdir, "_chatdft_exit.json")
    exit_code = None
    if os.path.isfile(exit_file):
        try:
            exit_code = json.load(open(exit_file)).get("exit_code")
        except Exception:
            pass

    # Check OUTCARs in rdir or immediate subdirs (e.g. 01_opt/02_freq, NEB 01..08, SC subdirs)
    outcars = []
    root_out = os.path.join(rdir, "OUTCAR")
    if os.path.isfile(root_out):
        outcars.append(root_out)
    else:
        outcars.extend(sorted(glob.glob(os.path.join(rdir, "*", "OUTCAR"))))

    has_accuracy = False
    has_scf = False
    for oc in outcars:
        try:
            with open(oc, "rb") as fh:
                fh.seek(max(0, os.path.getsize(oc) - 65536))
                tail = fh.read().decode("utf-8", errors="ignore")
            if "reached required accuracy" in tail or "Total CPU time used" in tail or "Voluntary context switches" in tail:
                has_accuracy = True
            if "energy(sigma->0)" in tail:
                has_scf = True
        except Exception:
            pass

    if exit_code == 0 and (has_accuracy or has_scf or not outcars):
        results[jid] = {{"status": "completed", "queue_state": "", "exit_code": 0, "detail": "Finished cleanly"}}
    elif exit_code == 0 and outcars and not has_accuracy:
        results[jid] = {{"status": "unconverged", "queue_state": "", "exit_code": 0, "detail": "Exited 0 without VASP completion footer"}}
    elif exit_code is not None and exit_code != 0:
        results[jid] = {{"status": "failed", "queue_state": "", "exit_code": exit_code, "detail": f"Job exited with code {{exit_code}}"}}
    elif has_accuracy:
        results[jid] = {{"status": "completed", "queue_state": "", "exit_code": 0, "detail": "OUTCAR completed"}}
    elif has_scf:
        results[jid] = {{"status": "unconverged", "queue_state": "", "exit_code": None, "detail": "No active queue entry; partial OUTCAR found"}}
    else:
        results[jid] = {{"status": "failed", "queue_state": "", "exit_code": None, "detail": "Not in queue and no OUTCAR produced"}}

print("CHATDFT_POLL_JSON:" + json.dumps(results))
"""
        rc, out, _ = self.ssh.run_text(f"python3 -c {shlex.quote(py_inspector)}", timeout=45)
        parsed: Dict[str, dict] = {}
        for line in out.splitlines():
            if line.startswith("CHATDFT_POLL_JSON:"):
                parsed = json.loads(line[len("CHATDFT_POLL_JSON:") :])
                break

        out_map: Dict[str, PollResult] = {}
        for j in jobs:
            info = parsed.get(j.job_id)
            if not info:
                out_map[j.job_id] = PollResult(
                    job_id=j.job_id,
                    scheduler_job_id=j.scheduler_job_id,
                    status=j.status,
                    detail="Poll unreachable",
                )
            else:
                out_map[j.job_id] = PollResult(
                    job_id=j.job_id,
                    scheduler_job_id=j.scheduler_job_id,
                    status=info["status"],
                    exit_code=info.get("exit_code"),
                    queue_state=info.get("queue_state", ""),
                    detail=info.get("detail", ""),
                )
        return out_map

    def cancel_job(self, job: JobRecord) -> bool:
        if not job.scheduler_job_id:
            return False
        sched = self.profile.scheduler.lower()
        cancel_bin = "scancel" if sched == "slurm" else "qdel"
        rc, _, _ = self.ssh.run_text(f"{cancel_bin} {shlex.quote(job.scheduler_job_id)}", timeout=15)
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
