"""Recorded GitHub replies for the change-proposal tests: a routed fake transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

RECORDINGS = Path(__file__).resolve().parent / "recordings" / "delivery"
HEAD = "1" * 40


def load(name: str) -> Any:
    return json.loads((RECORDINGS / name).read_text("utf-8"))


class FakeReply(requests.Response):
    def __init__(self, status: int, body: Any = None, headers: dict | None = None):
        super().__init__()
        self.status_code = status
        self._content = json.dumps(body).encode()
        self.headers.update(headers or {})


class Transport:
    """Routes ``METHOD /path`` to a recorded reply and records every call."""

    def __init__(self, monkeypatch, routes: dict[str, Any]):
        self.routes = routes
        self.calls: list[tuple[str, str, dict]] = []

        def request(session, method, url, **kwargs):
            return self._request(session, method, url, **kwargs)

        monkeypatch.setattr(requests.Session, "request", request)

    def _request(self, session, method, url, **kwargs):
        path = url.split("api.test", 1)[-1]
        key = f"{method.upper()} {path}"
        self.calls.append((method.upper(), path, kwargs))
        reply = self.routes.get(key)
        if reply is None:
            return FakeReply(404, {"message": "Not Found"})
        if callable(reply):
            reply = reply(kwargs)
        if isinstance(reply, FakeReply):
            return reply
        return FakeReply(200, reply)

    @property
    def writes(self) -> list[tuple[str, str, dict]]:
        return [c for c in self.calls if c[0] not in ("GET", "HEAD")]


class FakeGraphQL:
    """The GraphQL client with recorded replies; mutations are recorded."""

    def __init__(self, threads: Any | None = None, resolved: bool = False):
        self._threads = threads
        self._resolved = resolved
        self.mutations: list[tuple[str, tuple, dict]] = []

    def review_threads(self, owner, repo, number, after=None):
        return self._threads

    def review_thread_state(self, thread_id):
        if thread_id == "missing":
            return {"node": None}
        return {"node": {"id": thread_id, "isResolved": self._resolved}}

    def resolve_review_thread(self, thread_id):
        self.mutations.append(("resolve_review_thread", (thread_id,), {}))
        self._resolved = True
        return {
            "resolveReviewThread": {"thread": {"id": thread_id, "isResolved": True}}
        }

    def enable_pull_request_auto_merge(
        self, pull_request_id, merge_method="MERGE", expected_head_oid=None
    ):
        self.mutations.append(
            (
                "enable",
                (pull_request_id, merge_method),
                {"expected_head_oid": expected_head_oid},
            )
        )
        return {"enablePullRequestAutoMerge": {"pullRequest": {"number": 7}}}

    def disable_pull_request_auto_merge(self, pull_request_id):
        self.mutations.append(("disable", (pull_request_id,), {}))
        return {"disablePullRequestAutoMerge": {"pullRequest": {"number": 7}}}

    def mark_pull_request_ready_for_review(self, pull_request_id):
        self.mutations.append(("ready", (pull_request_id,), {}))
        return {"markPullRequestReadyForReview": {"pullRequest": {"isDraft": False}}}


def pull_routes(**extra: Any) -> dict[str, Any]:
    return {
        "GET /user": {"login": "octo"},
        "GET /repos/o/r/pulls/7": load("pull.json"),
        **extra,
    }


def make_api(monkeypatch, routes: dict[str, Any], graphql: FakeGraphQL | None = None):
    from github_agent.api_client import Api

    transport = Transport(monkeypatch, routes)
    api = Api(url="https://api.test", token="test-token")
    transport.calls.clear()
    if graphql is not None:
        api._graphql_client = graphql
    return api, transport
