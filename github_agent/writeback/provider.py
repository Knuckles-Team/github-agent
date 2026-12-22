"""``RepositoryProviderPort`` over the GitHub contents API.

The commit is conditional: the contents API ``sha`` carries the blob of the file
the intent expects, so GitHub refuses the write when the file changed. The
target ref is compared with the approved base revision before the write. The
idempotency key travels as the ``Effect-Key`` commit trailer.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from collections.abc import Callable
from typing import Any

import requests
from scion_sdk.ports.repository_provider import (
    BaseStale,
    ConditionalCommit,
    EffectKeyCommit,
    EffectKeyLookup,
    FileStateMismatch,
    RepositoryBusinessRuleRejected,
    RepositoryCommitReceipt,
    RepositoryFileRead,
)

from github_agent.request_paths import segment, segments

BUSINESS_API_OPERATION = "github.repository_contents.put"
_BRANCH_PREFIX = "refs/heads/"
_EXECUTABLE_MODE = "100755"


def _split(repository_id: str) -> tuple[str, str]:
    owner, _, repo = repository_id.partition("/")
    if not owner or not repo:
        raise RepositoryBusinessRuleRejected("repository id must be owner/repo")
    return owner, repo


def _branch(target_ref: str) -> str:
    if not target_ref.startswith(_BRANCH_PREFIX):
        raise RepositoryBusinessRuleRejected("only branch refs can be written")
    return target_ref.removeprefix(_BRANCH_PREFIX)


class GithubRepositoryProvider:
    """The provider port of one GitHub connection (``get_client`` result)."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.supports_conditional_update = False

    # -- transport ---------------------------------------------------------
    def _get(self, path: str, **params: Any) -> requests.Response:
        return self._client._session.get(
            url=f"{self._client.url}{path}",
            params=params or None,
            headers=self._client.headers,
        )

    async def _call(self, function: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.to_thread(function, *args)

    # -- capability --------------------------------------------------------
    async def verify_capability(self, repository_id: str) -> bool:
        """Live check: the token can push to the repository.

        Only after it passes does :attr:`supports_conditional_update` turn true.
        """
        owner, repo = _split(repository_id)
        response = await self._call(
            self._get, f"/repos/{segment(owner)}/{segment(repo)}"
        )
        permissions = response.json().get("permissions") if response.ok else None
        self.supports_conditional_update = bool(
            isinstance(permissions, dict) and permissions.get("push")
        )
        return self.supports_conditional_update

    # -- reads -------------------------------------------------------------
    def _file(
        self, owner: str, repo: str, revision: str, path: str
    ) -> tuple[bytes, str, bool] | None:
        response = self._get(
            f"/repos/{segment(owner)}/{segment(repo)}/contents/{segments(path)}",
            ref=revision,
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        body = response.json()
        data = base64.b64decode(body.get("content", ""))
        directory, _, name = path.rpartition("/")
        tree = self._get(
            f"/repos/{segment(owner)}/{segment(repo)}/git/trees/{segments(revision)}:{segments(directory)}"
            if directory
            else f"/repos/{segment(owner)}/{segment(repo)}/git/trees/{segments(revision)}"
        )
        tree.raise_for_status()
        mode = next(
            (
                e.get("mode")
                for e in tree.json().get("tree", [])
                if e.get("path") == name
            ),
            None,
        )
        return data, str(body["sha"]), mode == _EXECUTABLE_MODE

    async def read_file(
        self, repository_id: str, revision: str, relative_path: str
    ) -> RepositoryFileRead | None:
        """Independent read of one file at an exact revision."""
        owner, repo = _split(repository_id)
        found = await self._call(self._file, owner, repo, revision, relative_path)
        if found is None:
            return None
        return RepositoryFileRead(data=found[0], executable=found[2])

    # -- commit ------------------------------------------------------------
    def _head(self, owner: str, repo: str, branch: str) -> str:
        response = self._get(
            f"/repos/{segment(owner)}/{segment(repo)}/git/ref/heads/{segments(branch)}"
        )
        response.raise_for_status()
        return str(response.json()["object"]["sha"])

    def _commit(self, commit: ConditionalCommit) -> RepositoryCommitReceipt:
        owner, repo = _split(commit.repository_id)
        branch = _branch(commit.target_ref)
        if commit.executable:
            raise RepositoryBusinessRuleRejected(
                "the contents API cannot write an executable file"
            )
        if self._head(owner, repo, branch) != commit.base_revision:
            raise BaseStale()
        existing = self._file(owner, repo, commit.base_revision, commit.relative_path)
        blob_sha: str | None = None
        if commit.expected_file_digest is None:
            if existing is not None:
                raise FileStateMismatch("the file already exists")
        else:
            if (
                existing is None
                or hashlib.sha256(existing[0]).hexdigest()
                != commit.expected_file_digest
                or existing[2] != commit.expected_executable
            ):
                raise FileStateMismatch()
            blob_sha = existing[1]
        message = (
            f"Update {commit.relative_path}\n\nEffect-Key: {commit.idempotency_key}"
        )
        content = base64.b64encode(commit.payload).decode("ascii")
        body: dict[str, Any] = {
            "message": message,
            "content": content,
            "branch": branch,
        }
        if blob_sha is not None:
            body["sha"] = blob_sha
        response = self._client._session.put(
            url=(
                f"{self._client.url}/repos/{segment(owner)}/{segment(repo)}/contents/"
                f"{segments(commit.relative_path)}"
            ),
            json=body,
            headers=self._client.headers,
        )
        if response.status_code == 409:
            raise BaseStale()
        if response.status_code == 422:
            raise RepositoryBusinessRuleRejected(
                str(response.json().get("message", "rejected"))
            )
        response.raise_for_status()
        return RepositoryCommitReceipt(
            business_api_operation=BUSINESS_API_OPERATION,
            effect_revision=str(response.json()["commit"]["sha"]),
        )

    async def commit_file(
        self, operation: str, commit: ConditionalCommit
    ) -> RepositoryCommitReceipt:
        """Apply one conditional file commit through the contents API."""
        del operation
        return await self._call(self._commit, commit)

    # -- effect-key lookup -------------------------------------------------
    def _lookup(self, repository_id: str, target_ref: str, key: str) -> EffectKeyLookup:
        owner, repo = _split(repository_id)
        response = self._get(
            f"/repos/{segment(owner)}/{segment(repo)}/commits",
            sha=_branch(target_ref),
            per_page=100,
        )
        response.raise_for_status()
        trailer = re.compile(rf"^Effect-Key: {re.escape(key)}$", re.MULTILINE)
        found = tuple(
            EffectKeyCommit(
                revision=str(item["sha"]),
                parent_revision=str(item["parents"][0]["sha"]),
            )
            for item in response.json()
            if trailer.search(item["commit"]["message"]) and item.get("parents")
        )
        return EffectKeyLookup(complete=True, commits=found)

    async def find_commit_by_effect_key(
        self, repository_id: str, target_ref: str, key: str
    ) -> EffectKeyLookup:
        """Search the branch history for the ``Effect-Key`` trailer."""
        try:
            return await self._call(self._lookup, repository_id, target_ref, key)
        except (requests.RequestException, KeyError, ValueError):
            return EffectKeyLookup(complete=False, commits=())
