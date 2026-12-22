# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.7.0] - 2026-12-22

The package index also has a 2.6.0. It was published on 2026-11-12 from the code of 2.5.0 under a wrong tag, and it is older than 2.5.2. Use 2.7.0.

### Breaking
- Every tool that changes GitHub is served as destructive, small changes such as a comment or a label included. Each call needs `confirm=true` and the approval reference of the host; without them it is refused and sends no request. This applies to 58 of the 116 tools.
- `github_graphql` runs queries only. A mutation goes to `github_graphql_mutation`, which asks for a confirmation.
- `github_create_content`, `github_update_content` and `github_delete_content` need a `branch`, and `github_create_pull_request_review` needs an `event`. A review used to approve by default.
- Arguments of a request address are encoded. Pass names, paths and branches as they are on GitHub, not percent-encoded.

### Changed
- `github-mcp` and `python -m github_agent` start the same server with every declared tool.
- Repositories anchor the shared repository key of the knowledge graph.
- Require scion-sdk 0.17.1.
- The wheel holds only `github_agent`.

### Fixed
- A call reaches only the object that it names. A dot segment, an empty part and a stray slash are refused before a request is sent.
- The knowledge engine accepts the connector pack: every skill has a plain front matter and every prompt task has the form the engine wants.
- Security: findings of the scanner of levels P1 to P3.

## [2.5.2] - 2026-12-03

### Added
- Change-proposal delivery tools: list pull request reviews and review threads, resolve a thread, list check runs and the combined status of a ref, enable (owner approval, expected head) and disable auto-merge, close a pull request, mark it ready for review and list notifications; each reply maps to the shared change-proposal records.
- `GithubEventNormalizer` registered as the signed `normalize_scm_event` tool.
- Governed repository file effect tools (`github_repository_file_preview`, `_apply`, `_reconcile`) over the contents API with a conditional commit and the `Effect-Key` trailer.
- Delivery records map to the shared pull request, review, review thread and check run classes.

### Changed
- Review replies over 65,536 characters are refused before any request.

## [2.5.1] - 2026-12-03

### Changed
- Require scion-sdk 0.14.1. The server starts under the SDK's served-security profile and its owner-approval check.

## [2.5.0] - 2026-11-12

### Changed
- Destructive operations use the SDK's one declaration and guard: `merge_pull_request` and `update_dependabot_alert` are declared destructive, auto-merge asks for confirmation first, and every destructive tool takes the standard `confirm` argument. The connector-local `GITHUB_ALLOW_DESTRUCTIVE` setting and `allow_destructive_default` are removed; the one operator setting is `SCION_ALLOW_DESTRUCTIVE`.
- Require `scion-sdk[mcp,graphql]>=0.10.2,<0.11`.

## [2.4.15] - 2026-11-06

### Changed
- Connector surface: agent-definition prompts (operator, release manager, repository administrator, triage lead), task skills that name the served tools, tool-use contracts for all 101 tools, data locations and roles.
- Require `scion-sdk[mcp,graphql]>=0.9.0`; `uv.lock` relocked.
- The condensed action-routed `github_<domain>` tool modules and their tests are removed; `github_pulls_enable_auto_merge` and `github_pulls_disable_auto_merge` are typed tools, and the ingestion tools take typed arguments instead of `params_json`.

## [2.4.10] - 2026-10-30

### Changed
- Require scion-sdk>=0.6.4,<0.7.0; tests lint-clean (bare except, import order).

## [1.4.2] - 2026-07-19

### Fixed
- `create_repository` (`github_agent/api/api_client_repos.py`) silently
  ignored an `org` keyword argument and always POSTed to `/user/repos`,
  creating the repository under the caller's personal account even when an
  organization was explicitly requested. GitHub's `/user/repos` endpoint
  accepts an unrecognized `org` body field without erroring, so this was a
  silent wrong-target bug (a `201 Created` response, just in the wrong
  place) rather than a clean failure. `create_repository` now pops `org`
  out of kwargs and, when present, POSTs to `/orgs/{org}/repos` instead
  (`org` is used only as the URL path segment and is never sent in the
  JSON body) — matching the existing `create_organization_repository`
  endpoint. Calling with no `org` kwarg is unchanged (still `/user/repos`).

## [0.2.55] - 2026-04-29

### Added
- Initial release
