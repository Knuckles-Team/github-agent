"""The served connector, built the one way the console script builds it."""

from __future__ import annotations

from typing import Any


def served_mcp() -> Any:
    """A fresh server of the packaged connector."""
    from scion_sdk.connector import build_server

    return build_server("github_agent", command_args=["--transport", "stdio"])[1]
