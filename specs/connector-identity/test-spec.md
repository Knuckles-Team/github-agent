# CONN-GITHUB-AGENT-CONNECTOR-IDENTITY — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` | `tests/test_fleet_name.py::test_connector_name_is_the_fleet_name` | Every connector name in the package is `github-mcp`. |
| T-002 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002` | `tests/test_github_gql.py::test_wrapper_delegates_to_shared_graphql_client` | GraphQL calls use the shared client with the GitHub endpoint, bearer header and TLS profile. |
| T-003 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003` | `tests/test_startup.py::test_the_started_server_has_every_declared_tool` | The started server lists the declared tools, `github_normalize_scm_event` included. |

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` | n/a: the name is a constant of the package | n/a: the name is read from the package metadata | n/a: a constant | n/a: one value | n/a: a pure read | n/a: no request is sent | n/a: the name grants nothing | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` (a second name in the package fails the test) |
| `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003` | n/a: the start command takes the options of the SDK | n/a: a missing credential fails the first call, not the start | n/a: one process starts once | n/a: the server builds whole or not at all | n/a: a second start builds the same server | n/a: starting sends no request | n/a: the SDK checks the caller | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003` (a second server builder fails the test) |
