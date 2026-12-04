"""Normalize GitHub webhook deliveries to the SDK feedback events."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from scion_sdk.scm import ScmFeedbackEvent, ScmWebhookRefused

from github_agent.scm_records import PROVIDER, parse_time, to_change_proposal_ref

__all__ = ["GithubEventNormalizer"]

_DELIVERY_HEADER = "x-github-delivery"
_EVENT_HEADER = "x-github-event"

#: ``pull_request`` actions with a feedback kind (``closed`` is split on merge).
_PULL_ACTIONS = {
    "reopened": "proposal_reopened",
    "synchronize": "head_pushed",
}
_DIRECT_KINDS = {
    "pull_request_review": "review_submitted",
    "pull_request_review_comment": "review_comment",
}


def _header(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


def _refuse(detail: str) -> ScmWebhookRefused:
    return ScmWebhookRefused("SCM_EVENT_UNSUPPORTED", detail)


class GithubEventNormalizer:
    """A pure mapping table from GitHub event types to feedback kinds."""

    provider = PROVIDER

    def normalize(self, headers: Mapping[str, str], body: bytes) -> ScmFeedbackEvent:
        """Normalize one verified delivery; unsupported events refuse."""
        event = _header(headers, _EVENT_HEADER) or ""
        delivery = _header(headers, _DELIVERY_HEADER)
        if not delivery:
            raise _refuse("delivery header is missing")
        try:
            payload = json.loads(body)
        except ValueError as error:
            raise _refuse("body is not JSON") from error
        kind, pull, at = self._classify(event, payload)
        sender = payload.get("sender") or {}
        return ScmFeedbackEvent(
            event_id=delivery,
            provider=PROVIDER,
            kind=kind,  # type: ignore[arg-type]
            proposal=to_change_proposal_ref(self._with_repository(pull, payload)),
            actor=str(sender.get("login") or "unknown"),
            actor_kind="automated" if sender.get("type") == "Bot" else "person",
            at=parse_time(at),
            body_digest=hashlib.sha256(body).hexdigest(),
        )

    @staticmethod
    def _with_repository(pull: dict[str, Any], payload: Mapping[str, Any]) -> dict:
        repository = (payload.get("repository") or {}).get("full_name")
        base = dict(pull.get("base") or {})
        base.setdefault("repo", {"full_name": repository})
        if not (base.get("repo") or {}).get("full_name"):
            base["repo"] = {"full_name": repository}
        return {**pull, "base": base}

    def _classify(
        self, event: str, payload: dict[str, Any]
    ) -> tuple[str, dict[str, Any], str]:
        action = payload.get("action")
        if event == "pull_request":
            pull = payload["pull_request"]
            if action == "closed":
                kind = "proposal_merged" if pull.get("merged") else "proposal_closed"
            elif action in _PULL_ACTIONS:
                kind = _PULL_ACTIONS[action]
            else:
                raise _refuse(f"pull_request action {action!r}")
            return kind, pull, pull.get("updated_at") or pull["created_at"]
        if event in _DIRECT_KINDS:
            pull = payload["pull_request"]
            stamp = (payload.get("review") or payload.get("comment") or {}).get(
                "submitted_at"
            ) or (payload.get("comment") or {}).get("created_at")
            return _DIRECT_KINDS[event], pull, stamp or pull["updated_at"]
        if event == "issue_comment":
            issue = payload.get("issue") or {}
            if "pull_request" not in issue:
                raise _refuse("issue comment is not on a pull request")
            pull = issue["pull_request"]
            merged = {**issue, "head": issue.get("head") or pull.get("head")}
            if not merged["head"]:
                raise _refuse("issue comment carries no head commit")
            merged.setdefault("base", pull.get("base") or {"ref": "unknown"})
            return "conversation_comment", merged, payload["comment"]["created_at"]
        if event in ("check_run", "check_suite"):
            if action != "completed":
                raise _refuse(f"{event} action {action!r}")
            item = payload[event]
            pulls = item.get("pull_requests") or []
            if not pulls:
                raise _refuse(f"{event} belongs to no pull request")
            pull = dict(pulls[0])
            pull.setdefault("head", {"sha": item.get("head_sha")})
            pull["head"] = {**pull["head"], "sha": item.get("head_sha")}
            pull.setdefault("state", "open")
            pull.setdefault("user", {"login": "unknown"})
            stamp = item.get("completed_at") or item.get("updated_at")
            return "check_changed", pull, stamp
        if event == "push":
            # A push names a branch, not a proposal; it maps only when the
            # delivery lists the open pull requests of the branch.
            pulls = payload.get("pull_requests") or []
            if not pulls:
                raise _refuse("push is not tied to a pull request")
            pull = dict(pulls[0])
            pull["head"] = {**(pull.get("head") or {}), "sha": payload.get("after")}
            pull.setdefault("state", "open")
            pull.setdefault("user", {"login": "unknown"})
            stamp = (payload.get("head_commit") or {}).get("timestamp")
            if not stamp:
                raise _refuse("push carries no timestamp")
            return "head_pushed", pull, stamp
        raise _refuse(f"event {event!r}")
