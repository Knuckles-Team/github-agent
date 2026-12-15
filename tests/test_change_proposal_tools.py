"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.1 to R007.12: change-proposal tools over recorded replies."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from mcp.shared.exceptions import MCPError
from replay import FakeGraphQL, FakeReply, load, make_api, pull_routes
from scion_sdk.scm import ChangeProposalRef

from github_agent.scm_records import ScmRefusal, to_change_proposal_ref

HEAD = "1" * 40


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.1")
def test_get_pull_request_maps_to_change_proposal_ref(monkeypatch):
    api, _ = make_api(monkeypatch, pull_routes())
    reply = api.get_pull_request("o", "r", 7)
    assert reply.data.head["sha"] == HEAD
    assert reply.data.draft is False
    assert reply.data.mergeable_state == "clean"
    ref = to_change_proposal_ref(reply.data)
    assert ref == ChangeProposalRef(
        provider="github",
        repository="o/r",
        number=7,
        head_sha=HEAD,
        base_ref="main",
        state="open",
        author="octo",
        changed_lines=42,
    )
    with pytest.raises(ScmRefusal) as unknown:
        api.get_pull_request("o", "r", 99)
    assert unknown.value.code == "not_found"
    api, _ = make_api(
        monkeypatch, {"GET /user": {}, "GET /repos/o/r/pulls/7": FakeReply(403)}
    )
    with pytest.raises(ScmRefusal) as denied:
        api.get_pull_request("o", "r", 7)
    assert denied.value.code == "unauthorized"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.2")
def test_list_reviews_maps_reviewer_kind_and_commit(monkeypatch):
    api, transport = make_api(
        monkeypatch,
        pull_routes(**{"GET /repos/o/r/pulls/7/reviews": load("reviews.json")}),
    )
    records = api.list_pull_request_reviews("o", "r", 7, page=2, per_page=500)
    assert [(r["id"], r["reviewer_kind"], r["state"]) for r in records] == [
        ("11", "person", "approved"),
        ("12", "automated", "commented"),
    ]
    assert all(r["commit_sha"] == HEAD for r in records)
    sent = [c for c in transport.calls if c[1].endswith("/reviews")][0][2]["params"]
    assert sent == {"page": 2, "per_page": 100}
    with pytest.raises(ScmRefusal) as missing:
        api.list_pull_request_reviews("o", "r", 99)
    assert missing.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.3")
def test_review_threads_carry_resolved_state_and_cursor(monkeypatch):
    api, _ = make_api(
        monkeypatch, pull_routes(), FakeGraphQL(load("review_threads.json"))
    )
    page = api.list_pull_request_review_threads("o", "r", 7)
    assert page["next_cursor"] == "cursor-2"
    assert [
        (t["id"], t["resolved"], t["line"], t["comments"]) for t in page["threads"]
    ] == [
        ("PRRT_a", False, 10, ["C_1", "C_2"]),
        ("PRRT_b", True, 4, ["C_3"]),
    ]

    class Failing(FakeGraphQL):
        def review_threads(self, *args, **kwargs):
            raise ConnectionError("down")

    api, _ = make_api(monkeypatch, pull_routes(), Failing())
    with pytest.raises(ScmRefusal) as failed:
        api.list_pull_request_review_threads("o", "r", 7)
    assert failed.value.code == "transport_unavailable"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.4")
def test_resolve_review_thread_is_idempotent(monkeypatch):
    graphql = FakeGraphQL()
    api, _ = make_api(monkeypatch, pull_routes(), graphql)
    assert api.resolve_review_thread("PRRT_a") == {
        "thread_id": "PRRT_a",
        "isResolved": True,
    }
    assert api.resolve_review_thread("PRRT_a")["isResolved"] is True
    assert len(graphql.mutations) == 1
    with pytest.raises(ScmRefusal) as unknown:
        api.resolve_review_thread("missing")
    assert unknown.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.5")
def test_review_reply_is_one_write_tool_and_bounds_the_body(monkeypatch):
    path = "/repos/o/r/pulls/7/comments/5/replies"
    api, transport = make_api(
        monkeypatch, {"GET /user": {}, f"POST {path}": load("comment_reply.json")}
    )
    api.create_review_comment_reply("o", "r", 7, 5, "ok")
    assert [c[:2] for c in transport.writes] == [("POST", path)]
    transport.calls.clear()
    with pytest.raises(ScmRefusal) as oversized:
        api.create_review_comment_reply("o", "r", 7, 5, "x" * 65_537)
    assert oversized.value.code == "oversized"
    assert transport.calls == []
    with pytest.raises(ScmRefusal) as unknown:
        api.create_review_comment_reply("o", "r", 7, 6, "ok")
    assert unknown.value.code == "not_found"
    assert api.create_review_comment_reply.__name__ == "create_review_comment_reply"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.6")
def test_check_runs_map_status_and_conclusion(monkeypatch):
    api, _ = make_api(
        monkeypatch,
        pull_routes(
            **{
                f"GET /repos/o/r/commits/{HEAD}/check-runs": load("check_runs.json"),
                f"GET /repos/o/r/commits/{HEAD}/pulls": load("commit_pulls.json"),
            }
        ),
    )
    runs = api.list_check_runs_for_ref("o", "r", HEAD)
    assert [(r["name"], r["status"], r["conclusion"]) for r in runs] == [
        ("unit", "completed", "success"),
        ("lint", "in_progress", "none"),
    ]
    assert all(r["head_sha"] == HEAD and r["proposal"]["number"] == 7 for r in runs)
    with pytest.raises(ScmRefusal) as unknown:
        api.list_check_runs_for_ref("o", "r", "nope")
    assert unknown.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.7")
def test_combined_status_maps_each_context(monkeypatch):
    api, _ = make_api(
        monkeypatch,
        pull_routes(**{f"GET /repos/o/r/commits/{HEAD}/status": load("status.json")}),
    )
    combined = api.get_combined_status_for_ref("o", "r", HEAD, number=7)
    assert combined["state"] == "failure"
    assert [
        (c["name"], c["status"], c["conclusion"]) for c in combined["contexts"]
    ] == [
        ("ci/build", "completed", "success"),
        ("ci/deploy", "completed", "failure"),
    ]
    with pytest.raises(ScmRefusal) as unknown:
        api.get_combined_status_for_ref("o", "r", "nope", number=7)
    assert unknown.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.8")
def test_arm_needs_approval_ref_and_matching_head(monkeypatch):
    from fastmcp import Client

    from github_agent.mcp_server import OWNER_APPROVAL_OPERATIONS, get_mcp_instance

    assert "enable_pull_request_auto_merge" in OWNER_APPROVAL_OPERATIONS
    graphql = FakeGraphQL()
    api, transport = make_api(monkeypatch, pull_routes(), graphql)
    with pytest.raises(ScmRefusal) as moved:
        api.enable_pull_request_auto_merge("o", "r", 7, "2" * 40)
    assert moved.value.code == "head_mismatch"
    assert graphql.mutations == []
    armed = api.enable_pull_request_auto_merge("o", "r", 7, HEAD, "SQUASH")
    assert armed["armed"] is True
    assert graphql.mutations == [
        ("enable", ("PR_node7", "SQUASH"), {"expected_head_oid": HEAD})
    ]

    async def served() -> None:
        with patch(
            "sys.argv", ["github-mcp", "--transport", "stdio", "--auth-type", "none"]
        ):
            server = get_mcp_instance()[0]
        async with Client(server) as client:
            tool = {t.name: t for t in await client.list_tools()}[
                "github_enable_pull_request_auto_merge"
            ]
            assert "approval_ref" in tool.input_schema["properties"]
            with pytest.raises(MCPError, match="approval_required"):
                await client.call_tool(
                    "github_enable_pull_request_auto_merge",
                    {"owner": "o", "repo": "r", "number": 7, "expected_head_sha": HEAD},
                )

    transport.calls.clear()
    asyncio.run(served())
    assert transport.calls == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.9")
def test_disarm_is_idempotent_and_needs_no_approval(monkeypatch):
    from github_agent.mcp_server import OWNER_APPROVAL_OPERATIONS

    assert "disable_pull_request_auto_merge" not in OWNER_APPROVAL_OPERATIONS
    graphql = FakeGraphQL()
    api, _ = make_api(
        monkeypatch,
        pull_routes(**{"GET /repos/o/r/pulls/7": load("pull_armed.json")}),
        graphql,
    )
    assert api.disable_pull_request_auto_merge("o", "r", 7) == {
        "armed": False,
        "number": 7,
    }
    assert [m[0] for m in graphql.mutations] == ["disable"]
    graphql = FakeGraphQL()
    api, _ = make_api(monkeypatch, pull_routes(), graphql)
    assert api.disable_pull_request_auto_merge("o", "r", 7)["armed"] is False
    assert graphql.mutations == []
    with pytest.raises(ScmRefusal) as unknown:
        api.disable_pull_request_auto_merge("o", "r", 99)
    assert unknown.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.10")
def test_close_pull_request_is_destructive_and_idempotent(monkeypatch):
    from fastmcp import Client

    from github_agent.mcp_server import get_mcp_instance

    closed = load("pull_closed.json")
    api, transport = make_api(
        monkeypatch,
        pull_routes(**{"PATCH /repos/o/r/pulls/7": closed}),
    )
    assert api.close_pull_request("o", "r", 7) == {"number": 7, "state": "closed"}
    assert [c[:2] for c in transport.writes] == [("PATCH", "/repos/o/r/pulls/7")]
    api, transport = make_api(
        monkeypatch, pull_routes(**{"GET /repos/o/r/pulls/7": closed})
    )
    assert api.close_pull_request("o", "r", 7)["state"] == "closed"
    assert transport.writes == []

    async def hint() -> bool:
        with patch(
            "sys.argv", ["github-mcp", "--transport", "stdio", "--auth-type", "none"]
        ):
            server = get_mcp_instance()[0]
        async with Client(server) as client:
            tool = {t.name: t for t in await client.list_tools()}[
                "github_close_pull_request"
            ]
            assert "confirm" in tool.input_schema["properties"]
            return tool.annotations.destructive_hint

    assert asyncio.run(hint()) is True


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.11")
def test_mark_ready_is_idempotent(monkeypatch):
    graphql = FakeGraphQL()
    api, _ = make_api(
        monkeypatch,
        pull_routes(**{"GET /repos/o/r/pulls/7": load("pull_draft.json")}),
        graphql,
    )
    assert api.mark_pull_request_ready_for_review("o", "r", 7) == {
        "number": 7,
        "draft": False,
    }
    assert [m[0] for m in graphql.mutations] == ["ready"]
    graphql = FakeGraphQL()
    api, _ = make_api(monkeypatch, pull_routes(), graphql)
    assert api.mark_pull_request_ready_for_review("o", "r", 7)["draft"] is False
    assert graphql.mutations == []
    with pytest.raises(ScmRefusal) as unknown:
        api.mark_pull_request_ready_for_review("o", "r", 99)
    assert unknown.value.code == "not_found"


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.12")
def test_notifications_page_and_return_the_next_cursor(monkeypatch):
    import requests

    api, transport = make_api(
        monkeypatch, {"GET /user": {}, "GET /notifications": load("notifications.json")}
    )
    reply = api.list_notifications(since="2026-12-02T00:00:00Z", per_page=100)
    assert reply.data["next_since"] == "2026-12-02T09:30:00Z"
    assert [n["reason"] for n in reply.data["notifications"]] == [
        "review_requested",
        "mention",
    ]
    sent = transport.calls[-1][2]
    assert sent["params"]["since"] == "2026-12-02T00:00:00Z"
    assert sent["params"]["per_page"] == 50
    assert sent["timeout"] == 30.0
    api, _ = make_api(
        monkeypatch, {"GET /user": {}, "GET /notifications": FakeReply(401)}
    )
    with pytest.raises(ScmRefusal) as denied:
        api.list_notifications()
    assert denied.value.code == "unauthorized"

    def slow(session, method, url, **kwargs):
        raise requests.Timeout("slow")

    api, _ = make_api(monkeypatch, {"GET /user": {}})
    monkeypatch.setattr(requests.Session, "request", slow)
    with pytest.raises(ScmRefusal) as late:
        api.list_notifications()
    assert late.value.code == "deadline_exceeded"
