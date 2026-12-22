"""The governed repository file effect tool: one conditional file write.

The tool joins the SDK ``DurableWritableConnector`` and
``RepositoryEffectTransport`` to :class:`GithubRepositoryProvider`. A missing
provider capability or trusted write scope leaves the operation unavailable.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medulla.generated.write_back import SourceChangeSet
from scion_sdk.config import setting
from scion_sdk.connector_identity import connector_name
from scion_sdk.ports.repository_provider import RepositoryTreeKind
from scion_sdk.writeback.connector import DurableWritableConnector
from scion_sdk.writeback.durable_ledger import FileWriteBackLedger
from scion_sdk.writeback.repository_effect import RepositorySourceEffectIntent
from scion_sdk.writeback.repository_transport import (
    REPOSITORY_WRITE_SCOPES,
    RepositoryAdapterProfile,
    RepositoryEffectRefused,
    RepositoryEffectTransport,
    scopes_from_trusted_config,
)
from scion_sdk.writeback_sinks.governed import ledger_root
from scion_sdk.writeback_sinks.governed_audit import FileAuditReservation

from github_agent.request_paths import segment, segments
from github_agent.writeback.provider import (
    BUSINESS_API_OPERATION,
    GithubRepositoryProvider,
)

_MODES: dict[str, RepositoryTreeKind] = {
    "100644": "file",
    "100755": "file",
    "120000": "symlink",
    "160000": "submodule",
    "040000": "tree",
}


@dataclass(frozen=True)
class Environment:
    """The seams of one served call."""

    provider: GithubRepositoryProvider
    scope_config: dict[str, Any]
    profile: RepositoryAdapterProfile
    ledger: Any
    audit: Any
    base_tree: dict[str, RepositoryTreeKind]


def _base_tree(client: Any, repository_id: str, revision: str):
    owner, _, repo = repository_id.partition("/")
    response = client._session.get(
        url=f"{client.url}/repos/{segment(owner)}/{segment(repo)}/git/trees/{segments(revision)}",
        params={"recursive": "1"},
        headers=client.headers,
    )
    response.raise_for_status()
    return {
        entry["path"]: _MODES.get(str(entry.get("mode")), "file")
        for entry in response.json().get("tree", [])
    }


async def build_environment(
    change_set: SourceChangeSet, intent: RepositorySourceEffectIntent
) -> Environment | None:
    """Compose the live seams; ``None`` when a seam is unavailable."""
    from github_agent.auth import get_client

    scopes = setting(REPOSITORY_WRITE_SCOPES)
    if not scopes:
        return None
    client = await asyncio.to_thread(get_client)
    provider = GithubRepositoryProvider(client)
    await provider.verify_capability(intent.repository_id)
    directory = Path(ledger_root()) / change_set.change_set_id
    return Environment(
        provider=provider,
        scope_config={REPOSITORY_WRITE_SCOPES: scopes},
        profile=RepositoryAdapterProfile(
            business_api_operation=BUSINESS_API_OPERATION,
            max_payload_size=int(setting("GITHUB_WRITEBACK_MAX_PAYLOAD", 1_048_576)),
        ),
        ledger=FileWriteBackLedger(directory),
        audit=FileAuditReservation(directory),
        base_tree=await asyncio.to_thread(
            _base_tree, client, intent.repository_id, intent.base_revision
        ),
    )


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "code": "OPERATION_UNAVAILABLE", "reason": reason}


async def apply_repository_file(
    action: str, change_set: dict[str, Any], *, environment: Environment | None = None
) -> dict[str, Any]:
    """Register, preview, apply or reconcile one governed file effect."""
    record = SourceChangeSet.model_validate(change_set)
    intent = RepositorySourceEffectIntent.model_validate(
        record.desired_patch["repository_effect"]
    )
    env = environment or await build_environment(record, intent)
    if env is None:
        return _unavailable("missing trusted configuration")
    if not env.provider.supports_conditional_update:
        return _unavailable("missing provider capability")
    scopes = scopes_from_trusted_config(env.scope_config)
    if not any(
        s.repository_id == intent.repository_id and intent.target_ref in s.target_refs
        for s in scopes
    ):
        return _unavailable("missing trusted configuration")
    transport = RepositoryEffectTransport(
        env.provider,
        env.profile,
        scopes,
        repository_id=intent.repository_id,
        base_revision=intent.base_revision,
        base_tree=env.base_tree,
        ledger=env.ledger,
    )
    connector = DurableWritableConnector(
        connector_name("github_agent"), transport, env.ledger, audit=env.audit
    )
    try:
        if action in ("preview", "apply"):
            await connector.register(record)
        if action == "preview":
            observation = await connector.dry_run(record)
            return {
                "status": "previewed",
                "observation": observation.model_dump(mode="json"),
            }
        if action == "apply":
            attempt = await connector.apply(record)
            return {"status": "applied", "attempt": attempt.model_dump(mode="json")}
        if action == "reconcile":
            result = await connector.reconcile(record)
            return {
                "status": "reconciled",
                "effect_status": result.effect_status.value,
                "retry_allowed": result.retry_allowed,
            }
    except RepositoryEffectRefused as refusal:
        return {"status": "refused", "code": refusal.code}
    return {"status": "refused", "code": "UNKNOWN_ACTION"}
