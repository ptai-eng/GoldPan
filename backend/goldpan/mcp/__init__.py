"""Lazy PEP-562 exports for GoldPan MCP package (Tier 4).

Importing submodules (e.g., ``goldpan.mcp.roots`` or ``goldpan.mcp.schemas``)
never eagerly pulls in ``server.py`` or ``ChromaManager``.
"""

from typing import Any

__all__ = [
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "GoldPanMCPServer",
    "main",
]


def __getattr__(name: str) -> Any:
    if name in ("PROTOCOL_VERSION", "SUPPORTED_PROTOCOL_VERSIONS"):
        from . import protocol

        return getattr(protocol, name)
    if name in ("GoldPanMCPServer", "main"):
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
