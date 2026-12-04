"""ChatDFT 2.0 core package."""

from chatdft.config import ConnectionManager, ConnectionProfile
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
    "__version__",
]
