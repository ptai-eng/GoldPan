"""Backward-compatible entrypoint shim re-exporting ``goldpan.mcp`` (Tier 4)."""

from .mcp.protocol import PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS
from .mcp.server import GoldPanMCPServer, main

__all__ = [
    "GoldPanMCPServer",
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "main",
]

if __name__ == "__main__":
    main()
