"""An argument of a tool never leads a request out of the repository it names."""

import ast
import asyncio
import contextlib
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
import requests
from fastmcp import Client
from scion_sdk.connector import build_server
from scion_sdk.exceptions import ParameterError, RefusalError
from scion_sdk.mcp.call_context import APPROVAL_META_KEY

import github_agent
from github_agent.api_client import Api

ESCAPES = [
    "../../../x/y/contents/f",
    "a/../../../../x/y/contents/f",
    "%2e%2e/%2e%2e/%2e%2e/x/y/contents/f",
    "%2E./.%2E/%2e%2E/x/y/contents/f",
    "..%2f..%2f..%2fx%2fy%2fcontents%2ff",
    "%2e%2e%2f%2e%2e%2f%2e%2e%2fx%2fy",
    "%252e%252e/%252e%252e/x/y",
    "..\\..\\..\\x\\y",
    "%2e%2e%5c%2e%2e%5cx%5cy",
    "a/..",
]

REPO = ("o", "r")
CUTS = ["r#", "r?x=", "r/issues/1", "r%2Fissues", "", " "]
SINGLE = {
    "delete branch in repo": lambda api, v: api.delete_branch("o", v, "b"),
    "issue in repo": lambda api, v: api.create_issue("o", v, "t"),
    "issue of owner": lambda api, v: api.create_issue(v, "r", "t"),
    "comment on sha": lambda api, v: api.create_commit_comment(*REPO, v, "b"),
}
CALLS = {
    "read path": lambda api, v: api.get_contents(owner="o", repo="r", path=v),
    "read sha": lambda api, v: api.get_commit(*REPO, v),
    "read ref": lambda api, v: api.get_combined_status_for_ref(*REPO, v),
    "read branch": lambda api, v: api.get_branch_protection(*REPO, v),
    "write path": lambda api, v: api.create_content(*REPO, v, "m", "Yw==", branch="b"),
    "update path": lambda api, v: api.update_content(
        *REPO, v, "m", "Yw==", "s", branch="b"
    ),
    "delete path": lambda api, v: api.delete_content(*REPO, v, "m", "s", branch="b"),
    "write sha": lambda api, v: api.create_commit_comment(*REPO, v, "b"),
    "delete branch": lambda api, v: api.delete_branch(*REPO, v),
    "owner": lambda api, v: api.create_issue(v, "r", "t"),
    "repo": lambda api, v: api.create_issue("o", v, "t"),
}


def _api() -> Api:
    return Api(url="https://api.github.com")


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    """The address of every request that reaches the network layer."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    addresses: list[str] = []

    def send(self, request, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        response.request, response.url = request, request.url
        if not request.url.endswith("/user"):
            addresses.append(request.url)
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return addresses


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R023")
@pytest.mark.parametrize("value", ESCAPES)
@pytest.mark.parametrize("call", CALLS)
def test_a_dot_segment_in_an_argument_sends_nothing(call, value, sent) -> None:
    api = _api()
    with pytest.raises(RefusalError) as refused:
        CALLS[call](api, value)
    assert refused.value.reason == "INVALID_ARGUMENT"
    assert sent == []


def _served(name: str, arguments: dict[str, Any]):
    async def run():
        async with Client(build_server("github_agent", command_args=[])[1]) as client:
            tool = next(t for t in await client.list_tools() if t.name == name)
            offered = {"branch": "b", "confirm": True}
            arguments.update(
                {
                    k: v
                    for k, v in offered.items()
                    if k in tool.input_schema["properties"]
                }
            )
            return await client.call_tool(
                name,
                arguments,
                raise_on_error=False,
                meta={APPROVAL_META_KEY: "approval:1"},
            )

    return asyncio.run(run())


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R023")
@pytest.mark.parametrize(
    "name,arguments",
    [
        ("github_get_contents", {"path": ESCAPES[0]}),
        ("github_get_contents", {"path": ESCAPES[2]}),
        (
            "github_create_content",
            {
                "path": ESCAPES[0],
                "message": "m",
                "content": "Yw==",
            },
        ),
        (
            "github_create_commit_comment",
            {"sha": ESCAPES[0], "body": "b"},
        ),
    ],
)
def test_the_served_tool_refuses_a_dot_segment(name, arguments, sent) -> None:
    reply = _served(name, {"owner": "o", "repo": "r", **arguments})
    assert reply.is_error
    assert "an argument of the address" in reply.content[0].text
    assert sent == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R023")
@pytest.mark.parametrize("value", CUTS)
@pytest.mark.parametrize("call", SINGLE)
def test_an_argument_never_ends_or_extends_the_address(call, value, sent) -> None:
    api = _api()
    outcome = "refused"
    try:
        SINGLE[call](api, value)
    except RefusalError as refused:
        assert refused.reason == "INVALID_ARGUMENT"
    except ParameterError:
        outcome = "sent"  # the empty reply of the replaced network has no fields
    else:
        outcome = "sent"
    if value in ("r#", "r?x="):
        assert outcome == "sent"
        encoded = quote(value, safe="")
        assert len(sent) == 1 and f"/{encoded}/" in sent[0]
        assert "#" not in sent[0] and "?" not in sent[0]
    else:
        assert outcome == "refused" and sent == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R023")
@pytest.mark.parametrize(
    "path,wire",
    [
        (".github/workflows/ci.yml", ".github/workflows/ci.yml"),
        ("a..b/c", "a..b/c"),
        ("docs/...md", "docs/...md"),
        ("notes #1?.md", "notes%20%231%3F.md"),
        ("100%.md", "100%25.md"),
        ("/docs/", "docs"),
        ("", ""),
    ],
)
def test_an_ordinary_path_is_sent(path, wire, sent) -> None:
    api = _api()
    with contextlib.suppress(ParameterError):
        api.get_contents(owner="o", repo="r", path=path)
    addresses = [address.partition("?")[0] for address in sent]
    assert addresses == [f"https://api.github.com/repos/o/r/contents/{wire}"]


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R023")
def test_every_argument_of_an_address_is_encoded() -> None:
    root = Path(github_agent.__file__).parent
    found = []
    for file in sorted(root.rglob("*.py")):
        if file.name == "inspect_pr_checks.py":
            continue  # builds arguments of the gh program from what gh returned
        for node in ast.walk(ast.parse(file.read_text())):
            if not isinstance(node, ast.JoinedStr):
                continue
            text = "".join(
                str(part.value)
                for part in node.values
                if isinstance(part, ast.Constant)
            )
            if "/repos/" not in text and "/orgs/" not in text:
                continue
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    value = ast.unparse(part.value)
                    if not value.startswith(("segment(", "segments(")) and not (
                        value.endswith(".url") or value == "folder"
                    ):
                        found.append(f"{file.name}:{node.lineno} {value}")
    assert found == []
