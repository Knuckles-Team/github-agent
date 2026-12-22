"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.15: the served change-proposal tools over recorded replies."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
from typing import Any

import pytest
from fastmcp import Client
from mcp.shared.exceptions import MCPError
from replay import FakeGraphQL, Transport, load, pull_routes
from scion_sdk.connector import build_server
from scion_sdk.mcp.call_context import APPROVAL_META_KEY

from github_agent.scm_events import GithubEventNormalizer

HEAD = "1" * 40
SECRET = "-".join(("served", "fixture", "value"))


def _routes() -> dict[str, Any]:
    return pull_routes(
        **{
            "GET /repos/o/r/pulls/7/reviews": load("reviews.json"),
            f"GET /repos/o/r/commits/{HEAD}/check-runs": load("check_runs.json"),
            f"GET /repos/o/r/commits/{HEAD}/status": load("status.json"),
            f"GET /repos/o/r/commits/{HEAD}/pulls": load("commit_pulls.json"),
            "GET /notifications": load("notifications.json"),
            "POST /repos/o/r/pulls/7/comments/5/replies": load("comment_reply.json"),
        }
    )


def payload(result: Any) -> Any:
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def _signed(name: str) -> dict[str, Any]:
    recorded = load(f"webhooks/{name}.json")
    body = json.dumps(recorded["payload"]).encode()
    digest = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    return {
        "headers": {
            "X-GitHub-Event": recorded["event"],
            "X-GitHub-Delivery": recorded["delivery"],
            "X-Hub-Signature-256": digest,
        },
        "body": base64.b64encode(body).decode(),
    }


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.15")
def test_served_tools_and_normalizer_round_trip(monkeypatch):
    monkeypatch.setenv("GITHUB_URL", "https://api.test")
    monkeypatch.setenv("GITHUB_TOKEN", "served-token")
    monkeypatch.setenv("SCM_WEBHOOK_SECRET_REF", "env://SERVED_SCM_SECRET")
    monkeypatch.setenv("SERVED_SCM_SECRET", SECRET)
    monkeypatch.delenv("SCION_ALLOW_DESTRUCTIVE", raising=False)
    transport = Transport(monkeypatch, _routes())
    graphql = FakeGraphQL(load("review_threads.json"))
    monkeypatch.setattr("github_agent.auth.get_graphql_client", lambda *a, **k: graphql)
    base = {"owner": "o", "repo": "r"}
    approved = {APPROVAL_META_KEY: "approval:1"}

    async def call(
        client: Client,
        name: str,
        arguments: dict[str, Any],
        meta: dict[str, Any] | None = None,
    ):
        return await client.call_tool(name, arguments, raise_on_error=False, meta=meta)

    async def journey() -> None:
        async with Client(build_server("github_agent", command_args=[])[1]) as client:
            listed = {t.name for t in await client.list_tools()}
            served = {
                "github_get_pull_request",
                "github_list_pull_request_reviews",
                "github_list_pull_request_review_threads",
                "github_resolve_review_thread",
                "github_create_review_comment_reply",
                "github_list_check_runs_for_ref",
                "github_get_combined_status_for_ref",
                "github_enable_pull_request_auto_merge",
                "github_disable_pull_request_auto_merge",
                "github_close_pull_request",
                "github_mark_pull_request_ready_for_review",
                "github_list_notifications",
                "github_normalize_scm_event",
            }
            assert served <= listed

            pull = await call(client, "github_get_pull_request", {**base, "number": 7})
            assert not pull.is_error and HEAD in json.dumps(payload(pull))
            reviews = await call(
                client, "github_list_pull_request_reviews", {**base, "number": 7}
            )
            assert [r["reviewer_kind"] for r in payload(reviews)] == [
                "person",
                "automated",
            ]
            threads = await call(
                client, "github_list_pull_request_review_threads", {**base, "number": 7}
            )
            assert payload(threads)["next_cursor"] == "cursor-2"
            runs = await call(
                client, "github_list_check_runs_for_ref", {**base, "ref": HEAD}
            )
            assert len(payload(runs)) == 2
            status = await call(
                client, "github_get_combined_status_for_ref", {**base, "ref": HEAD}
            )
            assert payload(status)["state"] == "failure"
            notes = await call(client, "github_list_notifications", {})
            assert payload(notes)["data"]["next_since"] == "2026-12-02T09:30:00Z"

            before = len(transport.writes)
            resolved = await call(
                client,
                "github_resolve_review_thread",
                {"thread_id": "PRRT_a", "confirm": True},
                approved,
            )
            assert payload(resolved)["isResolved"] is True
            reply = await call(
                client,
                "github_create_review_comment_reply",
                {
                    **base,
                    "pull_number": 7,
                    "comment_id": 5,
                    "body": "ok",
                    "confirm": True,
                },
                approved,
            )
            assert not reply.is_error
            assert len(transport.writes) == before + 1

            # Refusals: the arm needs approval_ref, a moved head, an oversized
            # reply and an unknown pull request; none of them writes anything.
            writes, mutations = len(transport.writes), len(graphql.mutations)
            with pytest.raises(MCPError, match="approval_required"):
                await client.call_tool(
                    "github_enable_pull_request_auto_merge",
                    {**base, "number": 7, "expected_head_sha": HEAD},
                )
            moved = await call(
                client,
                "github_enable_pull_request_auto_merge",
                {
                    **base,
                    "number": 7,
                    "expected_head_sha": "2" * 40,
                    "approval_ref": "approval:1",
                    "confirm": True,
                },
                approved,
            )
            assert moved.is_error and "head_mismatch" in json.dumps(
                moved.content[0].text
            )
            oversized = await call(
                client,
                "github_create_review_comment_reply",
                {
                    **base,
                    "pull_number": 7,
                    "comment_id": 5,
                    "body": "x" * 65_537,
                    "confirm": True,
                },
                approved,
            )
            assert oversized.is_error and "oversized" in oversized.content[0].text
            unknown = await call(
                client, "github_get_pull_request", {**base, "number": 99}
            )
            assert unknown.is_error and "not_found" in unknown.content[0].text
            assert len(transport.writes) == writes
            assert len(graphql.mutations) == mutations

            # The signed webhook of each kind normalizes through the served tool.
            for name in (
                "pr_merged",
                "pr_closed",
                "pr_reopened",
                "pr_synchronize",
                "review",
                "review_comment",
                "issue_comment",
                "check_run",
                "check_suite",
                "push",
            ):
                event = await call(client, "github_normalize_scm_event", _signed(name))
                assert payload(event)["event_id"] == f"d-{name}"
            refused = await call(client, "github_normalize_scm_event", _signed("star"))
            assert payload(refused)["code"] == "SCM_EVENT_UNSUPPORTED"
            tampered = _signed("review")
            tampered["headers"]["X-Hub-Signature-256"] = "sha256=" + "0" * 64
            invalid = await call(client, "github_normalize_scm_event", tampered)
            assert payload(invalid)["code"] == "SCM_SIGNATURE_INVALID"

    asyncio.run(journey())
    assert GithubEventNormalizer().provider == "github"
