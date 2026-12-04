"""Map GitHub replies to the SDK change-proposal records, with typed refusals."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from scion_sdk.scm import (
    ChangeProposalRef,
    CheckRunRecord,
    ReviewRecord,
    ReviewThreadRecord,
)

PROVIDER = "github"

__all__ = [
    "ScmRefusal",
    "checked",
    "classify_failure",
    "parse_time",
    "to_change_proposal_ref",
    "to_check_run_record",
    "to_review_record",
    "to_review_thread_record",
]

_REVIEW_STATES = {
    "APPROVED": "approved",
    "CHANGES_REQUESTED": "changes_requested",
    "COMMENTED": "commented",
    "DISMISSED": "dismissed",
}
_STATUS_CONCLUSIONS = {
    "success": "success",
    "failure": "failure",
    "error": "failure",
    "pending": "pending",
}


class ScmRefusal(Exception):
    """A typed refusal: ``code`` is one of the stable codes of the spec rows."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def checked(response: Any) -> Any:
    """Return ``response`` or raise ``not_found`` / ``unauthorized`` for 404 / 401, 403."""
    status = getattr(response, "status_code", 200)
    if status == 404:
        raise ScmRefusal("not_found")
    if status in (401, 403):
        raise ScmRefusal("unauthorized")
    response.raise_for_status()
    return response


def classify_failure(error: Exception) -> ScmRefusal:
    """A typed refusal for a GraphQL or transport failure."""
    if isinstance(error, ScmRefusal):
        return error
    text = str(error).lower()
    if "could not resolve" in text or "not found" in text:
        return ScmRefusal("not_found")
    if "unauthor" in text or "forbidden" in text or "not accessible" in text:
        return ScmRefusal("unauthorized")
    return ScmRefusal("transport_unavailable", type(error).__name__)


def parse_time(value: Any) -> datetime:
    """An ISO 8601 GitHub timestamp (``Z`` suffix allowed) as a datetime."""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _dig(data: Mapping[str, Any], *path: str) -> Any:
    for key in path:
        if not isinstance(data, Mapping):
            return None
        data = data.get(key)  # type: ignore[assignment]
    return data


def to_change_proposal_ref(reply: Any) -> ChangeProposalRef:
    """A pull request reply as a :class:`ChangeProposalRef`.

    ``changed_lines`` is additions plus deletions.
    """
    pull = reply.model_dump() if hasattr(reply, "model_dump") else dict(reply)
    base = pull["base"]
    repository = _dig(base, "repo", "full_name") or _dig(
        pull, "head", "repo", "full_name"
    )
    return ChangeProposalRef(
        provider=PROVIDER,
        repository=str(repository),
        number=int(pull["number"]),
        head_sha=str(pull["head"]["sha"]),
        base_ref=str(base["ref"]),
        state=str(pull["state"]),
        author=str(_dig(pull, "user", "login")),
        changed_lines=int(pull.get("additions") or 0) + int(pull.get("deletions") or 0),
    )


def _is_automated(user: Mapping[str, Any] | None, review: Mapping[str, Any]) -> bool:
    login = str((user or {}).get("login") or "")
    return (
        login.endswith("[bot]")
        or (user or {}).get("type") == "Bot"
        or bool(review.get("performed_via_github_app"))
    )


def to_review_record(
    review: Mapping[str, Any], proposal: ChangeProposalRef
) -> ReviewRecord:
    """One review reply as a :class:`ReviewRecord`."""
    user = review.get("user")
    return ReviewRecord(
        id=str(review["id"]),
        proposal=proposal,
        reviewer=str((user or {}).get("login") or "unknown"),
        reviewer_kind="automated" if _is_automated(user, review) else "person",
        state=_REVIEW_STATES[str(review["state"]).upper()],
        commit_sha=str(review["commit_id"]),
        submitted_at=parse_time(review["submitted_at"]),
        run_key=f"github:review:{review['id']}",
    )


def to_review_thread_record(
    thread: Mapping[str, Any], proposal: ChangeProposalRef
) -> ReviewThreadRecord:
    """One GraphQL review thread node as a :class:`ReviewThreadRecord`."""
    comments = tuple(
        str(node["id"]) for node in (_dig(thread, "comments", "nodes") or [])
    )
    return ReviewThreadRecord(
        id=str(thread["id"]),
        proposal=proposal,
        path=str(thread.get("path") or "unknown"),
        line=int(thread.get("line") or thread.get("originalLine") or 1),
        resolved=bool(thread["isResolved"]),
        comments=comments,
    )


def to_check_run_record(
    run: Mapping[str, Any], proposal: ChangeProposalRef
) -> CheckRunRecord:
    """One check run, or one commit status context, as a :class:`CheckRunRecord`."""
    if "context" in run:  # a commit status context: completed, state as conclusion
        state = str(run["state"]).lower()
        return CheckRunRecord(
            id=f"status:{run.get('id', run['context'])}",
            proposal=proposal,
            head_sha=proposal.head_sha,
            name=str(run["context"]),
            status="completed",
            conclusion=_STATUS_CONCLUSIONS.get(state, state),
            url=str(run.get("target_url") or run.get("url") or "none"),
        )
    return CheckRunRecord(
        id=str(run["id"]),
        proposal=proposal,
        head_sha=str(run.get("head_sha") or proposal.head_sha),
        name=str(run["name"]),
        status=str(run["status"]),
        conclusion=str(run.get("conclusion") or "none"),
        url=str(run.get("html_url") or run.get("url") or "none"),
    )
