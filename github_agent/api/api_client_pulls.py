#!/usr/bin/env python
from typing import Literal

from pydantic import ValidationError
from scion_sdk.exceptions import (
    MissingParameterError,
    ParameterError,
    RefusalError,
    require_auth,
)
from scion_sdk.mcp.destructive import destructive_operation

from github_agent.api.api_client_base import BaseApiClient
from github_agent.github_input_models import (
    PullRequestModel,
)
from github_agent.github_response_models import (
    PullRequest,
    Response,
)
from github_agent.request_paths import segment
from github_agent.scm_records import (
    ScmRefusal,
    checked,
    classify_failure,
    to_change_proposal_ref,
    to_review_record,
    to_review_thread_record,
)


class Api(BaseApiClient):
    @require_auth
    def get_pull_requests(self, **kwargs) -> Response:
        """List pull requests for a repository."""
        if not kwargs.get("owner") or not kwargs.get("repo"):
            raise MissingParameterError("owner and repo are required")
        model = PullRequestModel(**kwargs)
        try:
            response, data = self._fetch_all_pages(
                f"/repos/{segment(model.owner)}/{segment(model.repo)}/pulls", model
            )
            parsed_data = [PullRequest(**item) for item in data]
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def create_pull_request(
        self, owner: str, repo: str, title: str, head: str, base: str, **kwargs
    ) -> Response:
        """Create a new pull request in a repository."""
        try:
            payload = {"title": title, "head": head, "base": base, **kwargs}
            response = self._session.post(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls",
                json=payload,
                headers=self.headers,
            )
            response.raise_for_status()
            parsed_data = PullRequest(**response.json())
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def update_pull_request(
        self, owner: str, repo: str, number: int, **kwargs
    ) -> Response:
        """Update a pull request."""
        try:
            response = self._session.patch(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}",
                json=kwargs,
                headers=self.headers,
            )
            response.raise_for_status()
            parsed_data = PullRequest(**response.json())
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @require_auth
    def get_pull_request(self, owner: str, repo: str, number: int) -> Response:
        """Get a single pull request."""
        try:
            response = self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}",
                headers=self.headers,
            )
            checked(response)
            parsed_data = PullRequest(**response.json())
            return Response(response=response, data=parsed_data)
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    @destructive_operation
    @require_auth
    def create_pull_request_review(
        self,
        owner: str,
        repo: str,
        number: int,
        event: Literal["APPROVE", "REQUEST_CHANGES", "COMMENT"],
        body: str | None = None,
        **kwargs,
    ) -> Response:
        """Create a review on a pull request.

        ``event`` is one of APPROVE, REQUEST_CHANGES, or COMMENT and has no
        default, because an approval can satisfy a merge rule. GitHub requires a
        ``body`` for REQUEST_CHANGES and COMMENT.
        """
        if event not in ("APPROVE", "REQUEST_CHANGES", "COMMENT"):
            raise RefusalError(
                "REVIEW_EVENT_REQUIRED",
                "state the event: APPROVE, REQUEST_CHANGES or COMMENT",
            )
        payload = {"event": event, **kwargs}
        if body is not None:
            payload["body"] = body
        response = self._session.post(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}/reviews",
            json=payload,
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data=response.json())

    @destructive_operation
    @require_auth
    def merge_pull_request(
        self,
        owner: str,
        repo: str,
        number: int,
        merge_method: str = "merge",
        commit_title: str | None = None,
        commit_message: str | None = None,
        sha: str | None = None,
    ) -> Response:
        """Merge a pull request (``merge_method`` is merge, squash, or rebase)."""
        payload: dict = {"merge_method": merge_method}
        if commit_title is not None:
            payload["commit_title"] = commit_title
        if commit_message is not None:
            payload["commit_message"] = commit_message
        if sha is not None:
            payload["sha"] = sha
        response = self._session.put(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}/merge",
            json=payload,
            headers=self.headers,
        )
        response.raise_for_status()
        return Response(response=response, data=response.json())

    @destructive_operation
    @require_auth
    def request_reviewers(
        self,
        owner: str,
        repo: str,
        number: int,
        reviewers: list | None = None,
        team_reviewers: list | None = None,
    ) -> Response:
        """Request individual and/or team reviewers on a pull request."""
        payload: dict = {}
        if reviewers is not None:
            payload["reviewers"] = reviewers
        if team_reviewers is not None:
            payload["team_reviewers"] = team_reviewers
        response = self._session.post(
            url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}/requested_reviewers",
            json=payload,
            headers=self.headers,
        )
        response.raise_for_status()
        try:
            return Response(response=response, data=PullRequest(**response.json()))
        except ValidationError as e:
            raise ParameterError(f"Invalid parameters: {e.errors()}") from e

    # --- change-proposal delivery operations (CONNECTOR-CONTENT-R007) -------
    def _graphql(self):
        """The GraphQL client, built on first use (tests may set it)."""
        client = getattr(self, "_graphql_client", None)
        if client is None:
            from github_agent.auth import get_graphql_client

            client = self._graphql_client = get_graphql_client()
        return client

    def _pull_json(self, owner: str, repo: str, number: int) -> dict:
        response = checked(
            self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}",
                headers=self.headers,
            )
        )
        return response.json()

    def _gql(self, call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception as error:  # typed refusal for every failure
            raise classify_failure(error) from error

    @require_auth
    def list_pull_request_reviews(
        self, owner: str, repo: str, number: int, page: int = 1, per_page: int = 100
    ) -> list[dict]:
        """List the reviews of a pull request as review records.

        GET /repos/{owner}/{repo}/pulls/{number}/reviews. ``per_page`` is at most 100.
        """
        proposal = to_change_proposal_ref(self._pull_json(owner, repo, number))
        response = checked(
            self._session.get(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}/reviews",
                params={"page": page, "per_page": min(int(per_page), 100)},
                headers=self.headers,
            )
        )
        return [
            to_review_record(review, proposal).model_dump(mode="json")
            for review in response.json()
            if str(review.get("state", "")).upper() != "PENDING"
        ]

    @require_auth
    def list_pull_request_review_threads(
        self, owner: str, repo: str, number: int, after: str | None = None
    ) -> dict:
        """List one page of 50 review threads of a pull request with the next cursor."""
        proposal = to_change_proposal_ref(self._pull_json(owner, repo, number))
        data = self._gql(self._graphql().review_threads, owner, repo, number, after)
        pull = ((data or {}).get("repository") or {}).get("pullRequest")
        if pull is None:
            raise ScmRefusal("not_found")
        connection = pull["reviewThreads"]
        page = connection.get("pageInfo") or {}
        return {
            "threads": [
                to_review_thread_record(node, proposal).model_dump(mode="json")
                for node in connection.get("nodes") or []
            ],
            "next_cursor": page.get("endCursor") if page.get("hasNextPage") else None,
        }

    @destructive_operation
    @require_auth
    def resolve_review_thread(self, thread_id: str) -> dict:
        """Resolve one review thread; a resolved thread is returned without a write."""
        gql = self._graphql()
        state = self._gql(gql.review_thread_state, thread_id)
        node = (state or {}).get("node")
        if not node:
            raise ScmRefusal("not_found")
        if node.get("isResolved"):
            return {"thread_id": thread_id, "isResolved": True}
        data = self._gql(gql.resolve_review_thread, thread_id)
        thread = ((data or {}).get("resolveReviewThread") or {}).get("thread") or {}
        return {"thread_id": thread_id, "isResolved": bool(thread.get("isResolved"))}

    @destructive_operation
    @require_auth
    def enable_pull_request_auto_merge(
        self,
        owner: str,
        repo: str,
        number: int,
        expected_head_sha: str,
        merge_method: str = "MERGE",
    ) -> dict:
        """Enable auto-merge for one expected head commit (owner approval required).

        Refuses with ``head_mismatch`` and arms nothing when the head differs.
        """
        pull = self._pull_json(owner, repo, number)
        if pull["head"]["sha"] != expected_head_sha:
            raise ScmRefusal(
                "head_mismatch",
                f"head is {pull['head']['sha']}, expected {expected_head_sha}",
            )
        data = self._gql(
            self._graphql().enable_pull_request_auto_merge,
            pull["node_id"],
            merge_method,
            expected_head_oid=expected_head_sha,
        )
        return {"armed": True, "number": number, "data": data}

    @destructive_operation
    @require_auth
    def disable_pull_request_auto_merge(
        self, owner: str, repo: str, number: int
    ) -> dict:
        """Disable auto-merge; a pull request without it returns ``armed`` false untouched."""
        pull = self._pull_json(owner, repo, number)
        if not pull.get("auto_merge"):
            return {"armed": False, "number": number}
        self._gql(self._graphql().disable_pull_request_auto_merge, pull["node_id"])
        return {"armed": False, "number": number}

    @destructive_operation
    @require_auth
    def close_pull_request(self, owner: str, repo: str, number: int) -> dict:
        """Close a pull request without merging; a closed one is returned untouched."""
        pull = self._pull_json(owner, repo, number)
        if pull["state"] == "closed":
            return {"number": number, "state": "closed"}
        response = checked(
            self._session.patch(
                url=f"{self.url}/repos/{segment(owner)}/{segment(repo)}/pulls/{segment(number)}",
                json={"state": "closed"},
                headers=self.headers,
            )
        )
        return {"number": number, "state": response.json().get("state", "closed")}

    @destructive_operation
    @require_auth
    def mark_pull_request_ready_for_review(
        self, owner: str, repo: str, number: int
    ) -> dict:
        """Mark a draft pull request ready; a non-draft returns ``draft`` false untouched."""
        pull = self._pull_json(owner, repo, number)
        if not pull.get("draft"):
            return {"number": number, "draft": False}
        self._gql(self._graphql().mark_pull_request_ready_for_review, pull["node_id"])
        return {"number": number, "draft": False}
