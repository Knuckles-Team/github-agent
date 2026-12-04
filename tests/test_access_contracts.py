"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R005: competency reads declare access contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from scion_sdk.access_contract import parse_access_contracts
from scion_sdk.connector import build_server
from scion_sdk.testing.surface_check import served_surface

CONTRACTS = (
    Path(__file__).resolve().parents[1]
    / "github_agent"
    / "ontology"
    / "access_contracts.ttl"
)
RECORDINGS = Path(__file__).resolve().parent / "recordings"
EXPECTED = {
    "pull_request": {
        "class": "PullRequest",
        "key": "node_id",
        "operation": "github_get_pull_requests",
        "columns": ("url", "state", "merged", "mergedAt", "changedPaths"),
    },
    "repository": {
        "class": "Repository",
        "key": "node_id",
        "operation": "github_get_repositories",
        "columns": ("name", "pushedAt"),
    },
}


def _local(iri: str) -> str:
    return re.split(r"[#/]", iri)[-1]


def _declared_terms() -> set[str]:
    text = (CONTRACTS.parent / "github.ttl").read_text(encoding="utf-8")
    return set(re.findall(r"^:(\w+)\s+a\s+owl:", text, flags=re.M))


def _competency_findings(
    contracts, tools: set[str], terms: set[str], recordings: Path
) -> list[str]:
    found: list[str] = []
    by_entity = {c.entity: c for c in contracts}
    for entity, want in EXPECTED.items():
        contract = by_entity.get(entity)
        if contract is None:
            found.append(f"{entity}: no contract")
            continue
        if contract.operation not in tools:
            found.append(f"{entity}: tool {contract.operation} is not served")
        if _local(contract.class_iri) != want["class"] or (
            want["class"] not in terms and "/ontology/core#" not in contract.class_iri
        ):
            found.append(f"{entity}: class {contract.class_iri} not in ontology")
        if contract.key_field != want["key"] or contract.access_kind != "mcp_tool":
            found.append(f"{entity}: wrong key or access kind")
        bound = {field: prop for prop, field in contract.predicates}
        for field in want["columns"]:
            if (
                field not in bound
                or _local(bound[field]) != field
                or ("/ontology/connector/" in bound[field] and field not in terms)
            ):
                found.append(f"{entity}: column {field} is not an ontology property")
        path = recordings / f"{entity}.json"
        if not path.is_file():
            found.append(f"{entity}: recording missing")
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        if not records:
            found.append(f"{entity}: recording is empty")
        for record in records:
            for field in {contract.key_field} | set(want["columns"]):
                if field not in record:
                    found.append(f"{entity}: recording lacks {field}")
    return found


def _contracts():
    return parse_access_contracts(CONTRACTS.read_text(encoding="utf-8"))


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R005")
def test_competency_contracts_certified() -> None:
    tools = served_surface(build_server("github_agent", command_args=[])[1]).tools
    assert (
        _competency_findings(_contracts(), tools, _declared_terms(), RECORDINGS) == []
    )


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R005")
def test_missing_tool_or_column_fails_certification(tmp_path: Path) -> None:
    entity, want = next(iter(EXPECTED.items()))
    (tmp_path / f"{entity}.json").write_text(json.dumps([{want["key"]: "x"}]))
    found = _competency_findings(_contracts(), set(), _declared_terms(), tmp_path)
    assert any("is not served" in f for f in found)
    assert any("recording lacks" in f for f in found)
