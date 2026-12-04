"""ChatDFT 2.0 — Personal High-Throughput Catalysis & Electrocatalysis DFT Workbench."""

from chatdft.advisor import ProjectAdvisor
from chatdft.archive import ArchiveManager
from chatdft.config import ConnectionManager, ConnectionProfile
from chatdft.harness import export_agent_harness
from chatdft.sdk import ChatDFT
from chatdft.storage import JobRecord, ProjectStore, SurfaceChargingFit

__version__ = "2.0.0"

__all__ = [
    "ChatDFT",
    "ConnectionManager",
    "ConnectionProfile",
    "ProjectStore",
    "JobRecord",
    "SurfaceChargingFit",
    "ArchiveManager",
    "ProjectAdvisor",
    "export_agent_harness",
    "__version__",
]
