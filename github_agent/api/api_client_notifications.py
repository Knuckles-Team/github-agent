#!/usr/bin/env python
import requests
from scion_sdk.exceptions import require_auth

from github_agent.api.api_client_base import BaseApiClient
from github_agent.github_response_models import Response
from github_agent.scm_records import ScmRefusal, checked

#: Wall-clock bound of one notification poll.
NOTIFICATION_DEADLINE_SECONDS = 30.0


class Api(BaseApiClient):
    @require_auth
    def list_notifications(
        self,
        since: str | None = None,
        participating: bool = False,
        page: int = 1,
        per_page: int = 50,
    ) -> Response:
        """List the notifications of the token's user since a cursor.

        GET /notifications. Returns the subject URL, reason and updated time of
        each thread and ``next_since``, the newest updated time to pass as
        ``since`` on the next poll.
        """
        params: dict[str, object] = {
            "participating": str(bool(participating)).lower(),
            "page": page,
            "per_page": min(int(per_page), 50),
        }
        if since:
            params["since"] = since
        try:
            response = checked(
                self._session.get(
                    url=f"{self.url}/notifications",
                    params=params,
                    headers=self.headers,
                    timeout=NOTIFICATION_DEADLINE_SECONDS,
                )
            )
        except requests.Timeout as error:
            raise ScmRefusal("deadline_exceeded") from error
        items = [
            {
                "id": item.get("id"),
                "reason": item.get("reason"),
                "updated_at": item.get("updated_at"),
                "subject_url": (item.get("subject") or {}).get("url"),
                "subject_type": (item.get("subject") or {}).get("type"),
                "repository": (item.get("repository") or {}).get("full_name"),
            }
            for item in response.json()
        ]
        stamps = [item["updated_at"] for item in items if item["updated_at"]]
        return Response(
            response=response,
            data={
                "notifications": items,
                "next_since": max(stamps) if stamps else since,
            },
        )
