"""Backward-compatible entrypoint shim re-exporting ``goldpan.mcp`` (Tier 4)."""

from .mcp.protocol import PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS
from .mcp.server import GoldPanMCPServer, main

__all__ = [
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "GoldPanMCPServer",
    "main",
]

if __name__ == "__main__":
    main()
