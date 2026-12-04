"""CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R006: one conditional file effect over the contents API."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from typing import Any

import pytest
from replay import Transport
from scion_sdk.connector_identity import connector_name
from scion_sdk.testing.writeback import make_writeback_fixture
from scion_sdk.testing.writeback_audit import InMemoryAuditReservation
from scion_sdk.writeback.durable_ledger import FileWriteBackLedger
from scion_sdk.writeback.repository_effect import RepositorySourceEffectIntent
from scion_sdk.writeback.repository_transport import (
    REPOSITORY_WRITE_SCOPES,
    RepositoryAdapterProfile,
)

from github_agent.auth import get_client
from github_agent.writeback.provider import (
    BUSINESS_API_OPERATION,
    GithubRepositoryProvider,
)
from github_agent.writeback.tool import Environment, apply_repository_file

BASE = "a" * 40
EFFECT = "e" * 40
OLD = b"old bytes\n"
NEW = b"new bytes\n"
PATH = "nested/file.txt"
BLOB = "b" * 40


def _tree(revision: str, executable: bool = False) -> dict[str, Any]:
    mode = "100755" if executable else "100644"
    return {"tree": [{"path": "file.txt", "mode": mode, "type": "blob"}]}


def _contents(data: bytes) -> dict[str, Any]:
    return {"content": base64.b64encode(data).decode(), "sha": BLOB}


def _routes(effect_data: bytes = NEW) -> dict[str, Any]:
    pushed: list[dict] = []

    def history(kwargs: dict) -> Any:
        return pushed

    def put(kwargs: dict) -> Any:
        pushed.append(
            {
                "sha": EFFECT,
                "parents": [{"sha": BASE}],
                "commit": {"message": kwargs["json"]["message"]},
            }
        )
        return {"commit": {"sha": EFFECT}}

    def file_at(kwargs: dict) -> Any:
        revision = (kwargs.get("params") or {}).get("ref")
        return _contents(OLD if revision == BASE else effect_data)

    return {
        "GET /user": {"login": "octo"},
        "GET /repos/o/r": {"permissions": {"push": True}},
        "GET /repos/o/r/git/ref/heads/main": {"object": {"sha": BASE}},
        f"GET /repos/o/r/contents/{PATH}": file_at,
        f"GET /repos/o/r/git/trees/{BASE}:nested": _tree(BASE),
        f"GET /repos/o/r/git/trees/{EFFECT}:nested": _tree(EFFECT),
        f"PUT /repos/o/r/contents/{PATH}": put,
        "GET /repos/o/r/commits": history,
    }


def _intent(profile: RepositoryAdapterProfile) -> RepositorySourceEffectIntent:
    return RepositorySourceEffectIntent.model_validate(
        {
            "schema_version": 1,
            "repository_id": "o/r",
            "target_ref": "refs/heads/main",
            "relative_path": PATH,
            "base_revision": BASE,
            "action": "update",
            "payload_base64": base64.b64encode(NEW).decode(),
            "payload_sha256": hashlib.sha256(NEW).hexdigest(),
            "payload_size": len(NEW),
            "executable": False,
            "adapter_contract_digest": profile.contract_digest(),
            "expected_file_digest": hashlib.sha256(OLD).hexdigest(),
            "expected_executable": False,
        }
    )


def _change_set(profile: RepositoryAdapterProfile) -> dict[str, Any]:
    intent = _intent(profile)
    change = make_writeback_fixture().change_set.model_copy(
        update={
            "connector_id": connector_name("github_agent"),
            "entity_id": "o/r",
            "base_source_version": BASE,
            "desired_patch": {"repository_effect": intent.model_dump(mode="json")},
            "field_scope": ["repository_effect"],
            "field_provenance": {"repository_effect": "fixture"},
        }
    )
    change = change.model_copy(update={"change_set_digest": change.canonical_digest()})
    return change.model_dump(mode="json")


def _environment(tmp_path, provider: GithubRepositoryProvider, profile) -> Environment:
    return Environment(
        provider=provider,
        scope_config={
            REPOSITORY_WRITE_SCOPES: json.dumps(
                [
                    {
                        "repository_id": "o/r",
                        "target_refs": ["refs/heads/main"],
                        "path_prefixes": ["nested"],
                    }
                ]
            )
        },
        profile=profile,
        ledger=FileWriteBackLedger(tmp_path),
        audit=InMemoryAuditReservation(),
        base_tree={"nested": "tree", PATH: "file"},
    )


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R006")
def test_tool_applies_one_conditional_file_effect(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_URL", "https://api.test")
    monkeypatch.setenv("GITHUB_TOKEN", "effect-token")
    transport = Transport(monkeypatch, _routes())
    profile = RepositoryAdapterProfile(
        business_api_operation=BUSINESS_API_OPERATION, max_payload_size=4096
    )
    change_set = _change_set(profile)
    key = change_set["idempotency_key"]

    async def journey() -> tuple[dict, GithubRepositoryProvider]:
        provider = GithubRepositoryProvider(get_client())
        # The capability is false until the live check passes.
        assert provider.supports_conditional_update is False
        env = _environment(tmp_path, provider, profile)
        unavailable = await apply_repository_file("apply", change_set, environment=env)
        assert unavailable["code"] == "OPERATION_UNAVAILABLE"
        assert transport.writes == []
        assert await provider.verify_capability("o/r") is True
        return await apply_repository_file(
            "apply", change_set, environment=env
        ), provider

    result, provider = asyncio.run(journey())
    assert result["status"] == "applied", result
    assert result["attempt"]["post_source_version"] == EFFECT

    puts = [call for call in transport.writes if call[0] == "PUT"]
    assert len(puts) == 1
    body = puts[0][2]["json"]
    # The conditional header: the expected blob rides as ``sha`` on the branch.
    assert body["sha"] == BLOB
    assert body["branch"] == "main"
    assert base64.b64decode(body["content"]) == NEW
    # The trailer carries the idempotency key.
    assert body["message"].endswith(f"Effect-Key: {key}")

    lookup = asyncio.run(
        provider.find_commit_by_effect_key("o/r", "refs/heads/main", key)
    )
    assert lookup.complete and lookup.commits[0].parent_revision == BASE


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R006")
def test_stale_base_refuses_before_any_write(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_URL", "https://api.test")
    monkeypatch.setenv("GITHUB_TOKEN", "effect-token")
    routes = _routes()
    routes["GET /repos/o/r/git/ref/heads/main"] = {"object": {"sha": "c" * 40}}
    transport = Transport(monkeypatch, routes)
    profile = RepositoryAdapterProfile(
        business_api_operation=BUSINESS_API_OPERATION, max_payload_size=4096
    )

    async def journey() -> dict:
        provider = GithubRepositoryProvider(get_client())
        await provider.verify_capability("o/r")
        env = _environment(tmp_path, provider, profile)
        return await apply_repository_file(
            "apply", _change_set(profile), environment=env
        )

    result = asyncio.run(journey())
    assert result["status"] == "refused" and result["code"] == "BASE_STALE"
    assert [c for c in transport.writes if c[0] == "PUT"] == []
