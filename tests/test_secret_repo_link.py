"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R011: a repository anchors the shared repository key node."""

from __future__ import annotations

import pytest
from scion_sdk.ingest.live_declaration import load_declaration
from scion_sdk.links import get_contract, key_node_id, normalize_key

from tests.link_harness import run_source, served_sources

pytestmark = pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R011")

CONTRACT = "secret-repo-reference"


def _repository_source():
    declaration = load_declaration("github_agent")
    return next(s for s in declaration.sources if s.source_id == "github-repositories")


def _repository(identifier: int, html_url: object) -> dict:
    return {
        "id": identifier,
        "full_name": f"Acme/widgets-{identifier}",
        "html_url": html_url,
        "updated_at": "2026-01-01T00:00:00Z",
    }


def test_the_repository_source_declares_an_anchor_edge() -> None:
    edges = _repository_source().edges
    assert len(edges) == 1
    assert (edges[0].contract, edges[0].role) == (CONTRACT, "anchor")
    assert edges[0].relationship == "hasLinkKey"


def test_repository_edge_mints_the_shared_key_through_the_contract() -> None:
    run = run_source(
        _repository_source(),
        [
            _repository(1, "https://GitHub.com/Acme/Widgets"),
            _repository(2, "https://github.com/acme/widgets.git"),
        ],
    )
    contract = get_contract(CONTRACT)
    key = normalize_key(contract, "https://github.com/acme/widgets")
    assert key == "repository:github.com/acme/widgets"
    edges = run.edges("hasLinkKey")
    assert len(edges) == 2
    assert {str(e.target) for e in edges} == {key_node_id(contract, key)}
    assert run.report.link_refusals == 0


def test_an_unusable_address_is_refused_for_that_edge_only() -> None:
    run = run_source(
        _repository_source(),
        [
            _repository(1, "https://github.com/acme/widgets"),
            _repository(2, "https://github.com/acme"),
        ],
    )
    assert run.report.state == "completed"
    assert len(run.edges("hasLinkKey")) == 1
    assert run.report.link_refusals == 1
    sample = run.report.link_refusal_samples[0]
    assert (sample.record_id, sample.code, sample.contract) == (
        "2",
        "LINK_KEY_INVALID",
        CONTRACT,
    )


def test_a_missing_address_emits_no_edge_and_no_refusal() -> None:
    run = run_source(_repository_source(), [_repository(1, ""), _repository(2, None)])
    assert run.edges("hasLinkKey") == []
    assert run.report.link_refusals == 0


def test_a_host_outside_the_forge_hosts_is_refused() -> None:
    run = run_source(
        _repository_source(),
        [_repository(1, "https://example.test/acme/widgets")],
    )
    assert run.edges("hasLinkKey") == []
    assert run.report.link_refusals == 1


def test_the_served_resource_carries_the_anchor_edge() -> None:
    served = served_sources("github_agent")["github-repositories"]
    assert served.record_type == "repository"
    assert [(e.contract, e.role, e.target_field) for e in served.edges] == [
        (CONTRACT, "anchor", "html_url")
    ]
