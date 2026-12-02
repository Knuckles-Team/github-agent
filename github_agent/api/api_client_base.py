#!/usr/bin/env python
import logging
import os
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

import requests
from pydantic import BaseModel
from scion_sdk.exceptions import (
    AuthError,
    MissingParameterError,
    UnauthorizedError,
)
from scion_sdk.tls.profile import ResolvedTLSProfile
from scion_sdk.tls.resolve import resolve_tls_profile
from scion_sdk.utilities import get_logger

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)
_VerifyValue = bool | str
_MANDATORY_VERIFY: _VerifyValue = True


def _default_timeout() -> tuple[float, float]:
    """(connect, read) timeout for every outbound request, env-overridable.

    A bounded timeout stops a single slow GitHub response from hanging an async
    handler up to the gateway's 300s and wedging the whole server for every
    concurrent caller (the failure mode behind stuck in-flight calls and child
    restarts). Override with GITHUB_HTTP_CONNECT_TIMEOUT / GITHUB_HTTP_READ_TIMEOUT.
    """
    connect = float(os.getenv("GITHUB_HTTP_CONNECT_TIMEOUT", "10"))
    read = float(os.getenv("GITHUB_HTTP_READ_TIMEOUT", "30"))
    return (connect, read)


class _TimeoutAdapter(requests.adapters.HTTPAdapter):
    """HTTPAdapter that applies a default timeout when a request sets none.

    Mounted on the session rather than subclassing Session, so test suites that
    replace ``requests.Session`` with a mock are unaffected (``mount`` is a no-op
    on a mock) while real requests still get a bounded timeout.
    """

    def __init__(self, timeout: tuple[float, float], *args, **kwargs):
        self._timeout = timeout
        super().__init__(*args, **kwargs)

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: None | float | tuple[float, float] | tuple[float, None] = None,
        verify: _VerifyValue = _MANDATORY_VERIFY,
        cert: None | bytes | str | tuple[bytes | str, bytes | str] = None,
        proxies: Mapping[str, str] | None = None,
    ) -> requests.Response:
        if verify is False:
            raise ValueError("transport certificate verification cannot be disabled")
        if timeout is None:
            timeout = self._timeout
        return super().send(
            request,
            stream=stream,
            timeout=timeout,
            verify=verify,
            cert=cert,
            proxies=proxies,
        )


class BaseApiClient:
    def __init__(
        self,
        url: str | None = "https://api.github.com",
        token: str | None = None,
        tls_profile: ResolvedTLSProfile | None = None,
        debug: bool = False,
    ):
        if debug:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.ERROR)

        if url is None:
            raise MissingParameterError

        self.tls_profile = tls_profile or resolve_tls_profile("github")
        self._session = self.tls_profile.configure_requests_session(requests.Session())
        self._session.timeout = 30  # type: ignore[attr-defined]
        _adapter = _TimeoutAdapter(_default_timeout())
        self._session.mount("https://", _adapter)
        self._session.mount("http://", _adapter)
        self.url = url.rstrip("/")
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self.debug = debug

        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        else:
            logger.warning("No token provided for GitHub API")

        try:
            response = self._session.get(
                url=f"{self.url}/user",
                headers=self.headers,
            )
            if response.status_code in (401, 403):
                logger.error("GitHub authentication was rejected")
                raise AuthError if response.status_code == 401 else UnauthorizedError
        except requests.exceptions.RequestException as e:
            logger.error("Operation failed: error_type=%s", type(e).__name__)

    def close(self) -> None:
        """Release transport resources and runtime-only TLS material."""
        self._session.close()
        self.tls_profile.cleanup()

    def _fetch_next_page(
        self, endpoint: str, model: T, header: dict, page: int
    ) -> list[dict]:
        """Fetch a single page of data from the specified endpoint"""
        model.page = page  # type: ignore[attr-defined]
        model.model_post_init(None)
        response = self._session.get(
            url=f"{self.url}{endpoint}" if endpoint.startswith("/") else endpoint,
            params=model.api_parameters,  # type: ignore[attr-defined]
            headers=header,
        )
        response.raise_for_status()
        page_data = response.json()
        return page_data if isinstance(page_data, list) else []

    def _get_total_pages(self, response: requests.Response) -> int:
        """Extract total pages from GitHub Link header"""
        link = response.headers.get("Link")
        if not link:
            return 1

        last_match = re.search(r'page=(\d+)>; rel="last"', link)
        if last_match:
            return int(last_match.group(1))
        return 1

    def _fetch_all_pages(
        self, endpoint: str, model: T
    ) -> tuple[requests.Response, list[dict]]:
        """Generic method to fetch all pages with parallelization if possible"""
        all_data = []

        initial_url = f"{self.url}{endpoint}" if endpoint.startswith("/") else endpoint

        response = self._session.get(
            url=initial_url,
            params=model.api_parameters,  # type: ignore[attr-defined]
            headers=self.headers,
        )
        response.raise_for_status()
        initial_data = response.json()

        if isinstance(initial_data, list):
            all_data.extend(initial_data)
        else:
            return response, [initial_data]

        total_pages = self._get_total_pages(response)

        # Bounded by default: an unset max_pages fetches only the first page so a
        # single list call can't pull an entire org/run-history (the cause of
        # multi-hundred-KB responses and gateway timeouts). Callers opt into more
        # by passing max_pages (use max_pages<=0 to mean "all pages").
        max_pages = getattr(model, "max_pages", None)
        if max_pages is None:
            max_pages = 1
        elif max_pages <= 0 or max_pages > total_pages:
            max_pages = total_pages
        model.max_pages = max_pages  # type: ignore[attr-defined]

        if max_pages > 1:
            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = []
                for page in range(2, max_pages + 1):
                    futures.append(
                        executor.submit(
                            self._fetch_next_page,
                            initial_url,
                            model,
                            self.headers,
                            page,
                        )
                    )

                for future in as_completed(futures):
                    try:
                        all_data.extend(future.result())
                    except Exception as e:
                        logger.error(
                            "Operation failed: error_type=%s", type(e).__name__
                        )

        return response, all_data
