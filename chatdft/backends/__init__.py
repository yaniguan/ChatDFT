"""Factory and exports for pluggable compute backends."""

from __future__ import annotations

from chatdft.backends.base import (
    HEAVY_SCRATCH_EXCLUDES,
    ComputeBackend,
    ConnectionCheck,
    PollResult,
    SubmissionResult,
)
from chatdft.backends.cloud import CloudBackend
from chatdft.backends.cluster import ClusterBackend
from chatdft.backends.k8s import K8sBackend
from chatdft.backends.local import LocalBackend
from chatdft.config import ConnectionProfile


def create_backend(profile: ConnectionProfile) -> ComputeBackend:
    if profile.type == "cluster":
        return ClusterBackend(profile)
    if profile.type == "cloud":
        return CloudBackend(profile)
    if profile.type == "k8s":
        return K8sBackend(profile)
    return LocalBackend(profile)


__all__ = [
    "ComputeBackend",
    "ClusterBackend",
    "CloudBackend",
    "K8sBackend",
    "LocalBackend",
    "ConnectionCheck",
    "SubmissionResult",
    "PollResult",
    "HEAVY_SCRATCH_EXCLUDES",
    "create_backend",
]
