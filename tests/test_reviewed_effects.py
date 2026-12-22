"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R020 and R021: the effect of every served tool."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import requests
from fastmcp import Client
from fastmcp.tools import Tool
from scion_sdk.connector import build_server
from scion_sdk.mcp.call_context import APPROVAL_META_KEY
from scion_sdk.transports.graphql import GraphQLClient

from github_agent.connector_contracts import EFFECTS

#: Each entry was read in the code: a read sends nothing that changes GitHub, ``write``
#: changes only the graph or the connector's own ledger, and every other tool changes
#: something on GitHub, so it is destructive.
REVIEWED = {
    "github_add_collaborator": "destructive",
    "github_cancel_workflow_run": "destructive",
    "github_close_pull_request": "destructive",
    "github_create_branch": "destructive",
    "github_create_commit_comment": "destructive",
    "github_create_content": "destructive",
    "github_create_issue": "destructive",
    "github_create_issue_comment": "destructive",
    "github_create_or_update_repo_secret": "destructive",
    "github_create_organization": "destructive",
    "github_create_organization_repository": "destructive",
    "github_create_pages": "destructive",
    "github_create_pull_request": "destructive",
    "github_create_pull_request_review": "destructive",
    "github_create_release": "destructive",
    "github_create_repository": "destructive",
    "github_create_review_comment": "destructive",
    "github_create_review_comment_reply": "destructive",
    "github_delete_branch": "destructive",
    "github_delete_branch_protection": "destructive",
    "github_delete_commit_comment": "destructive",
    "github_delete_content": "destructive",
    "github_delete_issue_comment": "destructive",
    "github_delete_organization": "destructive",
    "github_delete_pages": "destructive",
    "github_delete_release": "destructive",
    "github_delete_repo_secret": "destructive",
    "github_delete_repository": "destructive",
    "github_delete_review_comment": "destructive",
    "github_delete_workflow_run": "destructive",
    "github_disable_pull_request_auto_merge": "destructive",
    "github_discover_graphql_schema": "read",
    "github_enable_pull_request_auto_merge": "destructive",
    "github_get_branch": "read",
    "github_get_branch_protection": "read",
    "github_get_branches": "read",
    "github_get_collaborators": "read",
    "github_get_combined_status_for_ref": "read",
    "github_get_commit": "read",
    "github_get_commit_comment": "read",
    "github_get_commits": "read",
    "github_get_contents": "read",
    "github_get_dependabot_alert": "read",
    "github_get_dependabot_alerts": "read",
    "github_get_issue": "read",
    "github_get_issue_comment": "read",
    "github_get_issues": "read",
    "github_get_org_dependabot_alerts": "read",
    "github_get_org_members": "read",
    "github_get_org_repos": "read",
    "github_get_org_teams": "read",
    "github_get_organization": "read",
    "github_get_organization_membership": "read",
    "github_get_pages": "read",
    "github_get_pages_build_latest": "read",
    "github_get_pull_request": "read",
    "github_get_pull_requests": "read",
    "github_get_release": "read",
    "github_get_releases": "read",
    "github_get_repo_secret_public_key": "read",
    "github_get_repo_secrets": "read",
    "github_get_repositories": "read",
    "github_get_repository": "read",
    "github_get_review_comment": "read",
    "github_get_workflow_job_logs": "read",
    "github_get_workflow_run": "read",
    "github_get_workflow_run_jobs": "read",
    "github_get_workflow_runs": "read",
    "github_get_workflows": "read",
    "github_graphql": "read",
    "github_graphql_mutation": "destructive",
    "github_ingest_pipelines": "write",
    "github_ingest_repos": "write",
    "github_list_check_runs_for_ref": "read",
    "github_list_commit_comments": "read",
    "github_list_issue_comments": "read",
    "github_list_notifications": "read",
    "github_list_organizations": "read",
    "github_list_pages_builds": "read",
    "github_list_pull_request_review_threads": "read",
    "github_list_pull_request_reviews": "read",
    "github_list_repo_commit_comments": "read",
    "github_list_repo_issue_comments": "read",
    "github_list_repo_review_comments": "read",
    "github_list_review_comments": "read",
    "github_mark_pull_request_ready_for_review": "destructive",
    "github_merge_pull_request": "destructive",
    "github_normalize_scm_event": "read",
    "github_pulls_disable_auto_merge": "destructive",
    "github_pulls_enable_auto_merge": "destructive",
    "github_remove_collaborator": "destructive",
    "github_remove_organization_member": "destructive",
    "github_repository_file_apply": "destructive",
    "github_repository_file_preview": "read",
    "github_repository_file_reconcile": "write",
    "github_request_pages_build": "destructive",
    "github_request_reviewers": "destructive",
    "github_rerun_workflow_run": "destructive",
    "github_resolve_review_thread": "destructive",
    "github_search_code": "read",
    "github_search_issues": "read",
    "github_search_repositories": "read",
    "github_set_organization_membership": "destructive",
    "github_trigger_workflow_dispatch": "destructive",
    "github_update_branch_protection": "destructive",
    "github_update_commit_comment": "destructive",
    "github_update_content": "destructive",
    "github_update_dependabot_alert": "destructive",
    "github_update_issue": "destructive",
    "github_update_issue_comment": "destructive",
    "github_update_organization": "destructive",
    "github_update_pages": "destructive",
    "github_update_pull_request": "destructive",
    "github_update_release": "destructive",
    "github_update_repository": "destructive",
    "github_update_review_comment": "destructive",
}
HINTS = {"read": (True, False), "write": (False, False), "destructive": (False, True)}
APPROVED = {APPROVAL_META_KEY: "approval:1"}


def served() -> dict[str, Tool]:
    server = build_server("github_agent", command_args=[])[1]
    return {tool.name: tool for tool in asyncio.run(server.list_tools())}


def call(name: str, arguments: dict[str, Any], meta: dict[str, Any] | None = None):
    async def run():
        async with Client(build_server("github_agent", command_args=[])[1]) as client:
            return await client.call_tool(
                name, arguments, raise_on_error=False, meta=meta
            )

    return asyncio.run(run()).structured_content


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    """Every request that would leave the process."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.delenv("SCION_ALLOW_DESTRUCTIVE", raising=False)
    requests_sent: list[str] = []

    def rest(self, method, url, **kwargs):
        requests_sent.append(f"{method} {url}")
        raise AssertionError("no request may be made")

    def graphql(self, document, *args, **kwargs):
        requests_sent.append(document)
        return {"done": True}

    monkeypatch.setattr(requests.Session, "request", rest)
    monkeypatch.setattr(GraphQLClient, "_attempt", graphql)
    return requests_sent


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R020")
def test_every_served_tool_has_its_reviewed_effect() -> None:
    """A new, renamed or changed tool fails here until somebody has read its code."""
    tools = served()
    hints = {
        name: (tool.annotations.read_only_hint, tool.annotations.destructive_hint)
        for name, tool in tools.items()
    }
    assert hints == {name: HINTS[effect] for name, effect in REVIEWED.items()}
    assert {name: REVIEWED[name] for name in EFFECTS} == EFFECTS
    asks = {
        name
        for name, tool in tools.items()
        if "confirm" in tool.parameters["properties"]
    }
    assert asks == {
        name for name, effect in REVIEWED.items() if effect == "destructive"
    }


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R020")
@pytest.mark.parametrize(
    "name,arguments",
    [
        ("github_pulls_enable_auto_merge", {"owner": "o", "repo": "r", "number": 1}),
        ("github_pulls_disable_auto_merge", {"owner": "o", "repo": "r", "number": 1}),
        ("github_repository_file_apply", {"change_set": {}}),
        ("github_graphql_mutation", {"mutation": "mutation { x }"}),
        (
            "github_create_issue_comment",
            {"owner": "o", "repo": "r", "issue_number": 1, "body": "b"},
        ),
    ],
)
def test_a_tool_that_changes_github_sends_nothing_without_a_confirmation(
    name, arguments, sent
) -> None:
    assert call(name, arguments, APPROVED)["cancelled"] is True
    assert sent == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R021")
@pytest.mark.parametrize(
    "document",
    [
        "mutation { x }",
        "subscription { x }",
        "query A { viewer { login } } mutation B { x }",
    ],
)
def test_the_query_tool_refuses_a_mutation_before_any_request(document, sent) -> None:
    answer = call("github_graphql", {"query": document})
    assert answer["code"] == "GRAPHQL_MUTATION_REFUSED"
    assert "github_graphql_mutation" in answer["error"]
    assert sent == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R021")
def test_the_mutation_tool_runs_a_confirmed_mutation(sent) -> None:
    document = "mutation { x }"
    call("github_graphql_mutation", {"mutation": document, "confirm": True}, APPROVED)
    assert sent == [document]


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R021")
def test_a_query_runs_without_a_confirmation(sent) -> None:
    document = "query { viewer { login } }"
    call("github_graphql", {"query": document})
    assert sent == [document]


FILE = {"owner": "o", "repo": "r", "path": "f", "message": "m"}
REVIEW = {"owner": "o", "repo": "r", "number": 1}
CHOICES = [
    ("github_create_content", {**FILE, "content": "Yw=="}, "branch", "topic"),
    (
        "github_update_content",
        {**FILE, "content": "Yw==", "sha": "s"},
        "branch",
        "topic",
    ),
    ("github_delete_content", {**FILE, "sha": "s"}, "branch", "topic"),
    ("github_create_pull_request_review", REVIEW, "event", "COMMENT"),
]


def answer(name: str, arguments: dict[str, Any]):
    """The whole reply to a confirmed and approved call."""

    async def run():
        async with Client(build_server("github_agent", command_args=[])[1]) as client:
            return await client.call_tool(
                name,
                {**arguments, "confirm": True},
                raise_on_error=False,
                meta=APPROVED,
            )

    return asyncio.run(run())


@pytest.fixture
def bodies(monkeypatch) -> list[dict[str, Any]]:
    """The body of every request that changes something; GitHub is not called."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    seen: list[dict[str, Any]] = []

    def rest(self, method, url, **kwargs):
        if method != "GET":
            seen.append(kwargs["json"])
        response = requests.Response()
        response.status_code = 200
        response._content = b"{}"
        return response

    monkeypatch.setattr(requests.Session, "request", rest)
    return seen


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R022")
@pytest.mark.parametrize("name,arguments,choice,value", CHOICES)
def test_a_commit_or_review_that_leaves_the_choice_open_is_refused(
    name, arguments, choice, value, bodies
) -> None:
    empty = {**arguments, choice: value, "params_json": f'{{"{choice}": ""}}'}
    for left_open in (arguments, empty):
        reply = answer(name, left_open)
        assert reply.is_error
        assert choice in reply.content[0].text.lower()
    assert bodies == []


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R022")
@pytest.mark.parametrize("name,arguments,choice,value", CHOICES)
def test_a_stated_branch_and_event_reach_github(
    name, arguments, choice, value, bodies
) -> None:
    answer(name, {**arguments, choice: value})
    assert [body[choice] for body in bodies] == [value]
