"""ChatDFT Python SDK entrypoint."""

from chatdft.config import ConnectionManager


class ChatDFT:
    """High-level workbench client (workflows wired in subsequent modules)."""

    def __init__(self, connections_path: str | None = None) -> None:
        self.connections = ConnectionManager(connections_path)
