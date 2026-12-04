"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.13: webhooks normalize to feedback events."""

from __future__ import annotations

import json

import pytest
from replay import RECORDINGS, load
from scion_sdk.scm import ScmEventNormalizer, ScmWebhookRefused

from github_agent.scm_events import GithubEventNormalizer

KINDS = {
    "pr_merged": "proposal_merged",
    "pr_closed": "proposal_closed",
    "pr_reopened": "proposal_reopened",
    "pr_synchronize": "head_pushed",
    "review": "review_submitted",
    "review_comment": "review_comment",
    "issue_comment": "conversation_comment",
    "check_run": "check_changed",
    "check_suite": "check_changed",
    "push": "head_pushed",
}


def _deliver(name: str):
    recorded = load(f"webhooks/{name}.json")
    headers = {
        "X-GitHub-Event": recorded["event"],
        "X-GitHub-Delivery": recorded["delivery"],
    }
    return headers, json.dumps(recorded["payload"]).encode()


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R007.13")
def test_each_event_maps_to_one_feedback_kind():
    normalizer = GithubEventNormalizer()
    assert isinstance(normalizer, ScmEventNormalizer)
    for name, kind in KINDS.items():
        headers, body = _deliver(name)
        event = normalizer.normalize(headers, body)
        assert event.kind == kind, name
        assert event.event_id == f"d-{name}"
        assert event.provider == "github"
        assert event.proposal.number == 7
        assert event.proposal.head_sha == "1" * 40
        assert len(event.body_digest) == 64
    bot = normalizer.normalize(*_deliver("review_comment"))
    assert bot.actor_kind == "automated"
    for name in ("star", "issue_comment_plain"):
        with pytest.raises(ScmWebhookRefused) as refused:
            normalizer.normalize(*_deliver(name))
        assert refused.value.code == "SCM_EVENT_UNSUPPORTED"
    assert sorted(p.stem for p in (RECORDINGS / "webhooks").glob("*.json")) == sorted(
        [*KINDS, "star", "issue_comment_plain"]
    )
