#!/usr/bin/env python
from pydantic import ValidationError
from scion_sdk.exceptions import (
    ParameterError,
    require_auth,
)

from github_agent.api.api_client_base import BaseApiClient
from github_agent.github_input_models import (
    CommitModel,
)
from github_agent.github_response_models import (
    Commit,
    Response,
)
from github_agent.request_paths import segment, segments
from github_agent.scm_records import (
    ScmRefusal,
    checked,
    to_change_proposal_ref,
    to_check_run_record,
)


class Api(BaseApiClient):
    @require_auth
    def get_commits(self, **kwargs) -> Response:
        """List commits for a repository."""
        model = CommitModel(**kwargs)
        try:
            response, data = self._fetch_all_pages(
                f"/repos/{segment(model.owner)}/{segment(model.repo)}/commits", model
            )
            parsed_data = [Commit(**item) for item in data]
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @require_auth
    def get_commit(self, owner: str, repo: str, sha: str) -> Response:
        """Get a single commit in a repository."""
        response = self._session.get(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/commits/{segments(sha)}",
            headers=self.headers,
        )
        response.raise_for_status()
        try:
            parsed_data = Commit(**response.json())
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    def _proposal_for_ref(self, owner: str, repo: str, ref: str, number: int | None):
        """The change proposal a ref belongs to (``number`` skips the lookup)."""
        if number is None:
            found = checked(
                self._session.get(
                    url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/commits/{segments(ref)}/pulls",
                    headers=self.headers,
                )
            ).json()
            if not found:
                raise ScmRefusal("not_found", "no pull request for the ref")
            number = int(found[0]["number"])
        pull = checked(
            self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}",
                headers=self.headers,
            )
        ).json()
        return to_change_proposal_ref(pull)

    @require_auth
    def list_check_runs_for_ref(
        self,
        owner: str,
        repo: str,
        ref: str,
        page: int = 1,
        per_page: int = 100,
        number: int | None = None,
    ) -> list[dict]:
        """List the check runs of a commit as check run records.

        GET /repos/{owner}/{repo}/commits/{ref}/check-runs. ``number`` names the
        pull request; without it the pull request of the ref is looked up.
        """
        response = checked(
            self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/commits/{segments(ref)}/check-runs",
                params={"page": page, "per_page": min(int(per_page), 100)},
                headers=self.headers,
            )
        )
        proposal = self._proposal_for_ref(owner, repo, ref, number)
        return [
            to_check_run_record(run, proposal).model_dump(mode="json")
            for run in response.json().get("check_runs", [])
        ]

    @require_auth
    def get_combined_status_for_ref(
        self, owner: str, repo: str, ref: str, number: int | None = None
    ) -> dict:
        """Read the combined commit status of a ref, one record per context.

        GET /repos/{owner}/{repo}/commits/{ref}/status.
        """
        data = checked(
            self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/commits/{segments(ref)}/status",
                headers=self.headers,
            )
        ).json()
        proposal = self._proposal_for_ref(owner, repo, ref, number)
        return {
            "state": data.get("state"),
            "contexts": [
                to_check_run_record(status, proposal).model_dump(mode="json")
                for status in data.get("statuses", [])
            ],
        }
