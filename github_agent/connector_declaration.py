"""What GitHub provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)

from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence=(
        "Work with GitHub repositories, pull requests, issues, workflow runs, releases and organizations, "
        "with merges and deletes refused until you confirm them."
    ),
    asks=(
        "Which pull requests are open in octocat/Hello-World, and have their checks passed?",
        "Open an issue titled 'Docs typo' in my repository and add a comment with the page link.",
        "Show me the failed jobs of the latest workflow run and their logs.",
    ),
    example=ProfileExample(
        tool="github_get_repository",
        arguments={"owner": "octocat", "repo": "Hello-World"},
        text="Returns the description, default branch and visibility of the repository; nothing is changed.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Repositories",
            can_do="List, read, create, update and delete repositories, and manage who collaborates on one.",
            tools=(
                "github_get_repositories",
                "github_get_repository",
                "github_create_repository",
                "github_create_organization_repository",
                "github_update_repository",
                "github_delete_repository",
                "github_get_org_repos",
                "github_get_collaborators",
                "github_add_collaborator",
                "github_remove_collaborator",
            ),
        ),
        ProfilePurpose(
            purpose="Branches and protection",
            can_do="List, create and delete branches and read or change branch protection.",
            tools=("github_*_branch*",),
        ),
        ProfilePurpose(
            purpose="Files and commits",
            can_do="Read, create, update and delete files, preview and apply approved file changes, read commits and comment on them.",
            tools=(
                "github_*_content",
                "github_get_contents",
                "github_repository_file_*",
                "github_get_commit",
                "github_get_commits",
                "github_*_commit_comment",
                "github_list_commit_comments",
                "github_list_repo_commit_comments",
            ),
        ),
        ProfilePurpose(
            purpose="Pull requests",
            can_do="List, read, create, update, close, merge and mark pull requests ready, request reviewers and manage auto-merge.",
            tools=(
                "github_pulls_*",
                "github_get_pull_request",
                "github_get_pull_requests",
                "github_create_pull_request",
                "github_update_pull_request",
                "github_close_pull_request",
                "github_merge_pull_request",
                "github_mark_pull_request_ready_for_review",
                "github_request_reviewers",
                "github_enable_pull_request_auto_merge",
                "github_disable_pull_request_auto_merge",
            ),
        ),
        ProfilePurpose(
            purpose="Reviews",
            can_do="Read and write pull request reviews, inline review comments and review threads.",
            tools=(
                "github_create_pull_request_review",
                "github_list_pull_request_reviews",
                "github_list_pull_request_review_threads",
                "github_resolve_review_thread",
                "github_*_review_comment*",
            ),
        ),
        ProfilePurpose(
            purpose="Issues",
            can_do="List, read, create and update issues, and read and write comments on issues and pull requests.",
            tools=("github_*_issue", "github_get_issues", "github_*_issue_comment*"),
        ),
        ProfilePurpose(
            purpose="Workflows and checks",
            can_do="List workflows and runs, read job logs, trigger, re-run, cancel and delete runs, and read check runs and commit status.",
            tools=(
                "github_*_workflow*",
                "github_list_check_runs_for_ref",
                "github_get_combined_status_for_ref",
            ),
        ),
        ProfilePurpose(
            purpose="Actions secrets",
            can_do="List the names of repository secrets, and create, update or delete one.",
            tools=("github_*_repo_secret*", "github_get_repo_secrets"),
        ),
        ProfilePurpose(
            purpose="Releases",
            can_do="List, read, create, update and delete releases.",
            tools=("github_*_release", "github_get_releases"),
        ),
        ProfilePurpose(
            purpose="Pages",
            can_do="Enable, configure, rebuild and disable GitHub Pages and read its builds.",
            tools=("github_*_pages*",),
        ),
        ProfilePurpose(
            purpose="Organizations",
            can_do="Read, update and delete organizations, and manage their members, teams and membership.",
            tools=(
                "github_create_organization",
                "github_get_organization",
                "github_update_organization",
                "github_delete_organization",
                "github_list_organizations",
                "github_get_organization_membership",
                "github_set_organization_membership",
                "github_remove_organization_member",
                "github_get_org_members",
                "github_get_org_teams",
            ),
        ),
        ProfilePurpose(
            purpose="Security alerts",
            can_do="List and read Dependabot alerts for a repository or an organization, and change an alert's state.",
            tools=("github_*_dependabot_alert*",),
        ),
        ProfilePurpose(
            purpose="Search",
            can_do="Search code, issues and repositories across GitHub.",
            tools=("github_search_*",),
        ),
        ProfilePurpose(
            purpose="GraphQL",
            can_do="Run raw GraphQL queries and mutations and discover the GraphQL schema.",
            tools=("github_graphql", "github_discover_graphql_schema"),
        ),
        ProfilePurpose(
            purpose="Notifications and webhooks",
            can_do="List your notifications and verify a signed webhook delivery into a normalised event.",
            tools=("github_list_notifications", "github_normalize_scm_event"),
        ),
        ProfilePurpose(
            purpose="Knowledge graph",
            can_do="Load repositories and workflow runs into the knowledge graph.",
            tools=("github_ingest_*",),
        ),
    ),
    settings=(
        ProfileSetting(
            name="GITHUB_TOKEN",
            required=True,
            meaning="A GitHub personal access token or app token with the scopes for what you want to do.",
            example="your-token",
        ),
        ProfileSetting(
            name="GITHUB_URL",
            required=False,
            meaning="API address; defaults to GitHub.com and is set only for GitHub Enterprise Server.",
            example="https://github.example.com/api/v3",
        ),
        ProfileSetting(
            name="GITHUB_HTTP_READ_TIMEOUT",
            required=False,
            meaning="Seconds to wait for a reply from GitHub.",
            example="30",
        ),
    ),
)

DECLARATION = ConnectorDeclaration(
    title="GitHub",
    capabilities=(
        CapabilityClaim(id="git", tool="github_get_branch"),
        CapabilityClaim(id="ci", tool="github_get_workflows"),
    ),
    profile=PROFILE,
)
