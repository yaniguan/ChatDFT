"""Unified Connection Board configuration models and YAML/JSON profile manager."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONNECTIONS_PATH = REPO_ROOT / "configs" / "connections.yaml"
DEFAULT_PROJECTS_ROOT = REPO_ROOT / "projects"


class ConnectionProfile(BaseModel):
    """Unified connection profile for HPC Cluster (UGE/SGE/SLURM/PBS), Cloud SSH, K8s, or Local."""

    name: str = ""
    type: Literal["cluster", "cloud", "k8s", "local"] = "cluster"
    description: str = ""

    # SSH / Cluster / Cloud common fields
    host: str = ""
    user: str = ""
    port: int = 22
    identity_file: str = ""
    proxy_jump: str = ""
    ssh_options: List[str] = Field(
        default_factory=lambda: ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    )
    remote_base: str = "/tmp/chatdft"
    project_base: str = ""

    # Cluster scheduler fields
    scheduler: Literal["uge", "sge", "slurm", "pbs", "none"] = "slurm"
    account: str = ""
    partition: str = ""
    qos: str = ""
    gres: str = ""
    constraint: str = ""
    mem: str = ""
    pe: str = "dc*"
    nodes: int = 1
    ntasks: int = 32
    cpus_per_task: int = 1
    h_data: str = "4G"
    h_vmem: str = "16G"
    mem_per_cpu: str = "4G"
    walltime: str = "24:00:00"
    highp: bool = False
    exclusive: bool = False

    # Scientific runtime paths on remote target
    modules_init: str = "/u/local/Modules/default/init/modules.sh"
    modules: List[str] = Field(default_factory=list)
    conda_env: str = ""
    vasp_pp_path: str = ""
    vasp_bin: str = "vasp_std"
    bader_bin: str = "bader"
    chgsum_bin: str = "chgsum.pl"
    lobster_bin: str = "lobster"
    vaspkit_bin: str = "vaspkit"
    env_vars: Dict[str, str] = Field(default_factory=dict)

    # Cloud container fields
    container_runtime: str = ""  # "", "docker", "apptainer", "singularity"
    container_image: str = ""

    # Kubernetes fields
    kubeconfig: str = "~/.kube/config"
    context: str = ""
    namespace: str = "default"
    image: str = "python:3.11-slim"
    pvc_name: str = ""
    pvc_mount_path: str = "/workspace"
    cpu_request: str = "8"
    cpu_limit: str = "16"
    memory_request: str = "16Gi"
    memory_limit: str = "32Gi"
    gpu_limit: str = "0"
    ttl_seconds_after_finished: int = 86400

    # Local sandbox fields
    work_base: str = "./local_runs"
    execute_emt: bool = False

    def ssh_target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host


class ConnectionRegistry(BaseModel):
    default_connection: str = "hoffman2"
    connections: Dict[str, ConnectionProfile] = Field(default_factory=dict)


class ConnectionManager:
    """Loads, validates, updates, imports, and instantiates compute backends."""

    def __init__(self, config_path: Optional[Path | str] = None):
        env_path = os.getenv("CHATDFT_CONNECTIONS")
        self.config_path = Path(config_path or env_path or DEFAULT_CONNECTIONS_PATH).expanduser().resolve()
        self._registry = self._load()

    def _load(self) -> ConnectionRegistry:
        if not self.config_path.exists():
            return ConnectionRegistry(
                default_connection="local",
                connections={"local": ConnectionProfile(name="local", type="local")},
            )
        raw = self._parse_text(self.config_path.read_text(encoding="utf-8"))
        conns: Dict[str, ConnectionProfile] = {}
        for name, cfg in (raw.get("connections") or {}).items():
            data = dict(cfg or {})
            data["name"] = name
            conns[name] = ConnectionProfile.model_validate(data)
        default_conn = raw.get("default_connection") or (next(iter(conns)) if conns else "local")
        return ConnectionRegistry(default_connection=default_conn, connections=conns)

    @staticmethod
    def _parse_text(text: str) -> Dict[str, Any]:
        stripped = text.strip()
        if not stripped:
            return {}
        if stripped.startswith("{"):
            return json.loads(stripped)
        return yaml.safe_load(stripped) or {}

    def reload(self) -> None:
        self._registry = self._load()

    def save(self) -> Path:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "default_connection": self._registry.default_connection,
            "connections": {
                name: prof.model_dump(exclude={"name"}, exclude_defaults=False)
                for name, prof in self._registry.connections.items()
            },
        }
        self.config_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return self.config_path

    @property
    def default_name(self) -> str:
        return self._registry.default_connection

    def set_default(self, name: str) -> None:
        if name not in self._registry.connections:
            raise KeyError(f"Unknown connection profile: {name}")
        self._registry.default_connection = name
        self.save()

    def list_profiles(self) -> List[ConnectionProfile]:
        return list(self._registry.connections.values())

    def get_profile(self, name: Optional[str] = None) -> ConnectionProfile:
        target = name or self._registry.default_connection
        if target not in self._registry.connections:
            available = ", ".join(self._registry.connections.keys())
            raise KeyError(f"Connection '{target}' not found. Available: [{available}]")
        return self._registry.connections[target]

    def upsert_profile(self, name: str, data: Dict[str, Any] | ConnectionProfile, set_default: bool = False) -> ConnectionProfile:
        if isinstance(data, ConnectionProfile):
            prof = data.model_copy(update={"name": name})
        else:
            merged = dict(data)
            merged["name"] = name
            prof = ConnectionProfile.model_validate(merged)
        self._registry.connections[name] = prof
        if set_default:
            self._registry.default_connection = name
        self.save()
        return prof

    def remove_profile(self, name: str) -> None:
        if name in self._registry.connections:
            del self._registry.connections[name]
            if self._registry.default_connection == name and self._registry.connections:
                self._registry.default_connection = next(iter(self._registry.connections))
            self.save()

    def import_config_text(self, text: str, merge: bool = True) -> List[str]:
        """Import YAML or JSON connection profile(s) pasted or uploaded by the user."""
        raw = self._parse_text(text)
        imported: List[str] = []
        if "connections" in raw and isinstance(raw["connections"], dict):
            if not merge:
                self._registry.connections.clear()
            for name, cfg in raw["connections"].items():
                d = dict(cfg or {})
                d["name"] = name
                self._registry.connections[name] = ConnectionProfile.model_validate(d)
                imported.append(name)
            if raw.get("default_connection") in self._registry.connections:
                self._registry.default_connection = raw["default_connection"]
        elif "type" in raw or "host" in raw or "kubeconfig" in raw:
            name = raw.get("name") or raw.get("host") or "imported"
            raw["name"] = name
            self._registry.connections[name] = ConnectionProfile.model_validate(raw)
            imported.append(name)
        else:
            # Treat top-level mapping as {profile_name: profile_dict}
            for name, cfg in raw.items():
                if isinstance(cfg, dict):
                    d = dict(cfg)
                    d["name"] = name
                    self._registry.connections[name] = ConnectionProfile.model_validate(d)
                    imported.append(name)
        self.save()
        return imported

    def get_backend(self, name: Optional[str] = None):
        from chatdft.backends import create_backend

        profile = self.get_profile(name)
        return create_backend(profile)
