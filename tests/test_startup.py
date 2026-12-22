"""CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003: the process that starts is the declared connector."""

from __future__ import annotations

import asyncio
import runpy
import sys
from collections.abc import Callable
from unittest.mock import patch

import pytest
import tomllib
from fastmcp import FastMCP
from scion_sdk.cli import serve
from scion_sdk.connector import build_server

pytestmark = pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003")


def _module() -> None:
    runpy.run_module("github_agent", run_name="__main__")


@pytest.mark.parametrize("start", [serve, _module])
def test_the_started_server_has_every_declared_tool(start: Callable[[], None]) -> None:
    """The console script and ``python -m`` serve the same tools as the connector, the event normalizer included."""
    started: list[FastMCP] = []
    with (
        patch.object(
            FastMCP,
            "run",
            autospec=True,
            side_effect=lambda server, *a, **k: started.append(server),
        ),
        patch.object(sys, "argv", ["github-mcp"]),
    ):
        start()
    declared = build_server("github_agent", command_args=[])[1]
    names = {tool.name for tool in asyncio.run(started[0].list_tools())}
    assert names == {tool.name for tool in asyncio.run(declared.list_tools())}
    assert "github_normalize_scm_event" in names


def test_the_console_script_starts_the_declared_connector(
    pytestconfig: pytest.Config,
) -> None:
    project = tomllib.loads(
        (pytestconfig.rootpath / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert project["project"]["scripts"] == {"github-mcp": "scion_sdk.cli:serve"}
