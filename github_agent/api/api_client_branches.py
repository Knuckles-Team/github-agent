#!/usr/bin/env python
from pydantic import ValidationError
from scion_sdk.exceptions import (
    ParameterError,
    require_auth,
)
from scion_sdk.mcp.destructive import destructive_operation

from github_agent.api.api_client_base import BaseApiClient
from github_agent.github_input_models import (
    BranchModel,
)
from github_agent.github_response_models import (
    Branch,
    Response,
)
from github_agent.request_paths import segment, segments


class Api(BaseApiClient):
    @require_auth
    def get_branches(self, **kwargs) -> Response:
        """List branches for a repository."""
        model = BranchModel(**kwargs)
        try:
            response, data = self._fetch_all_pages(
                f"/repos/{segment(model.owner)}/{segment(model.repo)}/branches", model
            )
            parsed_data = [Branch(**item) for item in data]
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def create_branch(self, owner: str, repo: str, branch: str, ref: str) -> Response:
        """Create a new branch in a repository (using git ref creation)."""
        try:
            payload = {"ref": f"refs/heads/{branch}", "sha": ref}
            response = self._session.post(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/git/refs",
                json=payload,
                headers=self.headers,
            )
            response.raise_for_status()
            return Response(response=response, data=response.json())
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def delete_branch(self, owner: str, repo: str, branch: str) -> Response:
        """Delete a branch in a repository."""
        response = self._session.delete(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/git/refs/heads/{segments(branch)}",
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data={"status": "deleted"})

    @require_auth
    def get_branch(self, owner: str, repo: str, branch: str) -> Response:
        """Get a single branch in a repository."""
        response = self._session.get(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/branches/{segments(branch)}",
            headers=self.headers,
        )
        response.raise_for_status()
        try:
            parsed_data = Branch(**response.json())
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @require_auth
    def get_branch_protection(self, owner: str, repo: str, branch: str) -> Response:
        """Get branch protection configuration."""
        response = self._session.get(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/branches/{segments(branch)}/protection",
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data=response.json())

    @destructive_operation
    @require_auth
    def update_branch_protection(
        self, owner: str, repo: str, branch: str, protection_config: dict
    ) -> Response:
        """Update branch protection configuration."""
        response = self._session.put(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/branches/{segments(branch)}/protection",
            json=protection_config,
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data=response.json())

    @destructive_operation
    @require_auth
    def delete_branch_protection(self, owner: str, repo: str, branch: str) -> Response:
        """Delete branch protection configuration."""
        response = self._session.delete(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/branches/{segments(branch)}/protection",
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data={"status": "protection_deleted"})
