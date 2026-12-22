#!/usr/bin/env python
from pydantic import ValidationError
from scion_sdk.exceptions import (
    ParameterError,
    RefusalError,
    require_auth,
)
from scion_sdk.mcp.destructive import destructive_operation

from github_agent.api.api_client_base import BaseApiClient
from github_agent.github_input_models import (
    ContentModel,
)
from github_agent.github_response_models import (
    Content,
    Response,
)
from github_agent.request_paths import segment, segments


def _require_branch(branch: str) -> None:
    """GitHub commits to the default branch when a request names none."""
    if not isinstance(branch, str) or not branch.strip():
        raise RefusalError("BRANCH_REQUIRED", "name the branch that gets the commit")


class Api(BaseApiClient):
    @require_auth
    def get_contents(self, **kwargs) -> Response:
        """Get contents of a file or directory in a repository."""
        model = ContentModel(**kwargs)
        # An empty path, or a single slash, is the root folder of the repository.
        path = (model.path or "").strip("/")
        folder = segments(path) if path else ""
        try:
            response = self._session.get(
                url=f"{self.url}/repos/{segment(model.owner)}/{segment(model.repo)}/contents/{folder}",
                params=model.api_parameters,
                headers=self.headers,
            )
            response.raise_for_status()
            data = response.json()
            parsed_data: list[Content] | Content
            if isinstance(data, list):
                parsed_data = [Content(**item) for item in data]
            else:
                parsed_data = Content(**data)
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def create_content(
        self,
        owner: str,
        repo: str,
        path: str,
        message: str,
        content: str,
        branch: str,
        **kwargs,
    ) -> Response:
        """Create a file on the named branch of a repository."""
        _require_branch(branch)
        try:
            payload = {
                "message": message,
                "content": content,
                "branch": branch,
                **kwargs,
            }
            response = self._session.put(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/contents/{segments(path)}",
                json=payload,
                headers=self.headers,
            )
            response.raise_for_status()
            res_json = response.json()
            if not isinstance(res_json, dict) or "content" not in res_json:
                raise ParameterError("Invalid parameters: missing 'content' key")
            parsed_data = Content(**res_json["content"])
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def update_content(
        self,
        owner: str,
        repo: str,
        path: str,
        message: str,
        content: str,
        sha: str,
        branch: str,
        **kwargs,
    ) -> Response:
        """Update a file on the named branch of a repository."""
        _require_branch(branch)
        try:
            payload = {
                "message": message,
                "content": content,
                "sha": sha,
                "branch": branch,
                **kwargs,
            }
            response = self._session.put(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/contents/{segments(path)}",
                json=payload,
                headers=self.headers,
            )
            response.raise_for_status()
            res_json = response.json()
            if not isinstance(res_json, dict) or "content" not in res_json:
                raise ParameterError("Invalid parameters: missing 'content' key")
            parsed_data = Content(**res_json["content"])
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def delete_content(
        self,
        owner: str,
        repo: str,
        path: str,
        message: str,
        sha: str,
        branch: str,
        **kwargs,
    ) -> Response:
        """Delete a file on the named branch of a repository."""
        _require_branch(branch)
        try:
            payload = {"message": message, "sha": sha, "branch": branch, **kwargs}
            response = self._session.delete(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/contents/{segments(path)}",
                json=payload,
                headers=self.headers,
            )
            response.raise_for_status()
            return Response(response=response, data=response.json())
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e
