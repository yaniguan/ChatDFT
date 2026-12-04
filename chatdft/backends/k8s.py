"""Kubernetes Batch Job Backend (`batch/v1` Job + ConfigMap + Shared PVC)."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from chatdft.backends.base import ComputeBackend, ConnectionCheck, PollResult, SubmissionResult
from chatdft.backends.ssh_transport import SSHTransport
from chatdft.storage.models import JobRecord


class K8sBackend(ComputeBackend):
    """Submits DFT calculations as native Kubernetes `batch/v1` Jobs."""

    def _kubectl_cmd(self) -> List[str]:
        cmd = ["kubectl"]
        if self.profile.kubeconfig:
            kc = Path(self.profile.kubeconfig).expanduser()
            if kc.exists():
                cmd.extend(["--kubeconfig", str(kc)])
        if self.profile.context:
            cmd.extend(["--context", self.profile.context])
        if self.profile.namespace:
            cmd.extend(["-n", self.profile.namespace])
        return cmd

    @staticmethod
    def k8s_slug(name: str) -> str:
        s = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
        return (s[:52] or "chatdft-job").rstrip("-")

    def test_connection(self) -> ConnectionCheck:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                self._kubectl_cmd() + ["version", "--client=false", "-o", "json"],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if proc.returncode != 0:
                return ConnectionCheck(
                    ok=False,
                    connection=self.profile.name,
                    backend_type="k8s",
                    latency_ms=elapsed,
                    error=proc.stderr.strip() or proc.stdout.strip() or "kubectl failed",
                )
            info = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
            sv = info.get("serverVersion", {}).get("gitVersion", "connected")
            return ConnectionCheck(
                ok=True,
                connection=self.profile.name,
                backend_type="k8s/job",
                latency_ms=elapsed,
                scheduler_info=f"k8s {sv}",
                vasp_ok=True,
                potcar_ok=bool(self.profile.pvc_name),
                details={
                    "namespace": self.profile.namespace,
                    "image": self.profile.image,
                    "pvc_name": self.profile.pvc_name,
                },
            )
        except Exception as exc:
            return ConnectionCheck(
                ok=False,
                connection=self.profile.name,
                backend_type="k8s",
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
        slots = int(ntasks or self.profile.ntasks or 16)
        lines = [
            "#!/bin/bash",
            "set -e",
            f'export CHATDFT_MPIRUN="mpirun --allow-run-as-root -np {slots}"',
            f'export VASP_COMMAND="mpirun --allow-run-as-root -np {slots} {self.profile.vasp_bin}"',
            'export ASE_VASP_COMMAND="${VASP_COMMAND}"',
        ]
        if self.profile.vasp_pp_path:
            lines.append(f'export VASP_PP_PATH="{self.profile.vasp_pp_path}"')
        lines.extend(run_commands)
        return "\n".join(lines) + "\n"

    def build_manifests(self, k8s_job_name: str, local_dir: Path, work_subdir: str, script_filename: str = "job.sh") -> str:
        """Build multi-document ConfigMap (inputs tar.gz base64) + batch/v1 Job YAML."""
        p = self.profile
        tar_b64 = base64.b64encode(
            SSHTransport.build_tar_gz_bytes(local_dir, exclude_names=("k8s_manifest.yaml",))
        ).decode("ascii")
        cm_name = f"{k8s_job_name}-inputs"
        mount_root = p.pvc_mount_path.rstrip("/")
        work_path = f"{mount_root}/{work_subdir.lstrip('/')}"

        resources: Dict[str, Dict[str, str]] = {
            "requests": {"cpu": str(p.cpu_request), "memory": str(p.memory_request)},
            "limits": {"cpu": str(p.cpu_limit), "memory": str(p.memory_limit)},
        }
        if p.gpu_limit and str(p.gpu_limit) != "0":
            resources["limits"]["nvidia.com/gpu"] = str(p.gpu_limit)

        volumes: List[Dict[str, Any]] = [{"name": "inputs-cm", "configMap": {"name": cm_name}}]
        mounts: List[Dict[str, Any]] = [{"name": "inputs-cm", "mountPath": "/chatdft-inputs", "readOnly": True}]
        if p.pvc_name:
            volumes.append({"name": "workspace-pvc", "persistentVolumeClaim": {"claimName": p.pvc_name}})
            mounts.append({"name": "workspace-pvc", "mountPath": mount_root})
        else:
            volumes.append({"name": "workspace-empty", "emptyDir": {}})
            mounts.append({"name": "workspace-empty", "mountPath": mount_root})

        cm_doc = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": cm_name, "namespace": p.namespace},
            "data": {"bundle.tar.gz.b64": tar_b64},
        }
        job_doc = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": k8s_job_name,
                "namespace": p.namespace,
                "labels": {"app": "chatdft"},
            },
            "spec": {
                "backoffLimit": 0,
                "ttlSecondsAfterFinished": p.ttl_seconds_after_finished,
                "template": {
                    "metadata": {"labels": {"app": "chatdft", "chatdft-job": k8s_job_name}},
                    "spec": {
                        "restartPolicy": "Never",
                        "volumes": volumes,
                        "containers": [
                            {
                                "name": "dft-runner",
                                "image": p.image,
                                "workingDir": work_path,
                                "command": [
                                    "bash",
                                    "-lc",
                                    f"mkdir -p {work_path} && base64 -d /chatdft-inputs/bundle.tar.gz.b64 | tar -xzf - -C {work_path} && cd {work_path} && bash {script_filename}",
                                ],
                                "resources": resources,
                                "volumeMounts": mounts,
                            }
                        ],
                    },
                },
            },
        }
        return yaml.safe_dump_all([cm_doc, job_doc], sort_keys=False)

    def submit_job(
        self,
        local_dir: Path,
        remote_rel_path: str,
        script_filename: str = "job.sh",
    ) -> SubmissionResult:
        k8s_name = self.k8s_slug(f"dft-{local_dir.name}-{int(time.time()) % 100000}")
        manifest_yaml = self.build_manifests(k8s_name, local_dir, remote_rel_path, script_filename)
        manifest_file = local_dir / "k8s_manifest.yaml"
        manifest_file.write_text(manifest_yaml, encoding="utf-8")
        work_path = f"{self.profile.pvc_mount_path.rstrip('/')}/{remote_rel_path.lstrip('/')}"
        try:
            proc = subprocess.run(
                self._kubectl_cmd() + ["apply", "-f", str(manifest_file)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                return SubmissionResult(
                    ok=False,
                    remote_dir=work_path,
                    script_path=str(manifest_file),
                    error=proc.stderr.strip() or proc.stdout.strip(),
                )
            return SubmissionResult(
                ok=True,
                scheduler_job_id=k8s_name,
                remote_dir=work_path,
                script_path=str(manifest_file),
                raw_output=proc.stdout.strip(),
            )
        except Exception as exc:
            return SubmissionResult(ok=False, remote_dir=work_path, script_path=str(manifest_file), error=str(exc))

    def poll_jobs(self, jobs: Sequence[JobRecord]) -> Dict[str, PollResult]:
        if not jobs:
            return {}
        proc = subprocess.run(
            self._kubectl_cmd() + ["get", "jobs", "-l", "app=chatdft", "-o", "json"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        items = {}
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            for item in json.loads(proc.stdout).get("items", []):
                items[item["metadata"]["name"]] = item.get("status", {})

        out: Dict[str, PollResult] = {}
        for j in jobs:
            st = items.get(j.scheduler_job_id)
            if not st:
                out[j.job_id] = PollResult(job_id=j.job_id, scheduler_job_id=j.scheduler_job_id, status=j.status)
            elif st.get("succeeded", 0) >= 1:
                out[j.job_id] = PollResult(
                    job_id=j.job_id, scheduler_job_id=j.scheduler_job_id, status="completed", exit_code=0
                )
            elif st.get("failed", 0) >= 1:
                out[j.job_id] = PollResult(
                    job_id=j.job_id, scheduler_job_id=j.scheduler_job_id, status="failed", exit_code=1
                )
            elif st.get("active", 0) >= 1:
                out[j.job_id] = PollResult(job_id=j.job_id, scheduler_job_id=j.scheduler_job_id, status="running")
            else:
                out[j.job_id] = PollResult(job_id=j.job_id, scheduler_job_id=j.scheduler_job_id, status="queued")
        return out

    def cancel_job(self, job: JobRecord) -> bool:
        if not job.scheduler_job_id:
            return False
        proc = subprocess.run(
            self._kubectl_cmd() + ["delete", "job", job.scheduler_job_id, "--ignore-not-found=true"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0

    def fetch_compact_outputs(
        self,
        remote_dir: str,
        local_out_dir: Path,
        include_doscar: bool = False,
    ) -> List[Path]:
        local_out_dir.mkdir(parents=True, exist_ok=True)
        return []
