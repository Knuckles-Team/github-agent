# GitHub

[Pages](https://knuckles-team.github.io/github-agent/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=github-agent) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/github-agent)](https://pypi.org/project/github-agent/) [![License](https://img.shields.io/pypi/l/github-agent)](LICENSE) [![CI](https://github.com/Knuckles-Team/github-agent/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/github-agent/actions/workflows/connector.yml)

Work with GitHub repositories, pull requests, issues, workflow runs, releases and organizations, with merges and deletes refused until you confirm them.

## What you can ask

- Which pull requests are open in octocat/Hello-World, and have their checks passed?
- Open an issue titled 'Docs typo' in my repository and add a comment with the page link.
- Show me the failed jobs of the latest workflow run and their logs.

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="GitHub tools")`. Arbora serves this connector as the fleet server `github-agent`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `github-agent`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install github-agent
GITHUB_TOKEN=your-token github-agent --transport stdio
```

## Example

Returns the description, default branch and visibility of the repository; nothing is changed.

```python
act(
    op="fleet.call",
    params={
        "server": "github-agent",
        "tool": "github_get_repository",
        "arguments": {"owner": "octocat", "repo": "Hello-World"},
    },
)
```

## Tools by purpose

115 tools; 54 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Repositories | List, read, create, update and delete repositories, and manage who collaborates on one. | `github_add_collaborator`, `github_create_organization_repository`, `github_create_repository`, `github_delete_repository`, `github_remove_collaborator`, `github_update_repository` |
| Branches and protection | List, create and delete branches and read or change branch protection. | `github_create_branch`, `github_delete_branch`, `github_delete_branch_protection`, `github_update_branch_protection` |
| Files and commits | Read, create, update and delete files, preview and apply approved file changes, read commits and comment on them. | `github_create_commit_comment`, `github_create_content`, `github_delete_commit_comment`, `github_delete_content`, `github_repository_file_apply`, `github_repository_file_reconcile`, `github_update_commit_comment`, `github_update_content` |
| Pull requests | List, read, create, update, close, merge and mark pull requests ready, request reviewers and manage auto-merge. | `github_close_pull_request`, `github_create_pull_request`, `github_disable_pull_request_auto_merge`, `github_enable_pull_request_auto_merge`, `github_mark_pull_request_ready_for_review`, `github_merge_pull_request`, `github_pulls_disable_auto_merge`, `github_pulls_enable_auto_merge`, `github_request_reviewers`, `github_update_pull_request` |
| Reviews | Read and write pull request reviews, inline review comments and review threads. | `github_create_pull_request_review`, `github_create_review_comment`, `github_create_review_comment_reply`, `github_delete_review_comment`, `github_resolve_review_thread`, `github_update_review_comment` |
| Issues | List, read, create and update issues, and read and write comments on issues and pull requests. | `github_create_issue`, `github_create_issue_comment`, `github_delete_issue_comment`, `github_update_issue`, `github_update_issue_comment` |
| Workflows and checks | List workflows and runs, read job logs, trigger, re-run, cancel and delete runs, and read check runs and commit status. | `github_cancel_workflow_run`, `github_delete_workflow_run`, `github_rerun_workflow_run`, `github_trigger_workflow_dispatch` |
| Actions secrets | List the names of repository secrets, and create, update or delete one. | `github_create_or_update_repo_secret`, `github_delete_repo_secret` |
| Releases | List, read, create, update and delete releases. | `github_create_release`, `github_delete_release`, `github_update_release` |
| Pages | Enable, configure, rebuild and disable GitHub Pages and read its builds. | `github_create_pages`, `github_delete_pages`, `github_request_pages_build`, `github_update_pages` |
| Organizations | Read, update and delete organizations, and manage their members, teams and membership. | `github_create_organization`, `github_delete_organization`, `github_remove_organization_member`, `github_set_organization_membership`, `github_update_organization` |
| Security alerts | List and read Dependabot alerts for a repository or an organization, and change an alert's state. | `github_update_dependabot_alert` |
| Search | Search code, issues and repositories across GitHub. | none |
| GraphQL | Run raw GraphQL queries and mutations and discover the GraphQL schema. | `github_graphql` |
| Notifications and webhooks | List your notifications and verify a signed webhook delivery into a normalised event. | none |
| Knowledge graph | Load repositories and workflow runs into the knowledge graph. | `github_ingest_pipelines`, `github_ingest_repos` |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `GITHUB_TOKEN` | yes | A GitHub personal access token or app token with the scopes for what you want to do. |
| `GITHUB_URL` | no | API address; defaults to GitHub.com and is set only for GitHub Enterprise Server. |
| `GITHUB_HTTP_READ_TIMEOUT` | no | Seconds to wait for a reply from GitHub. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
