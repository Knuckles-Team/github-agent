# CONN-GITHUB-AGENT-CONNECTOR-IDENTITY — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

`pyproject.toml` declares the fleet name once. The manifest, fingerprints and ingest binding carry the same name.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk, fastmcp
- **Storage**: N/A; the connector stores nothing
- **Testing**: pytest; the proof level each row names
- **Target Platform**: Linux containers
- **Project Type**: connector (MCP server)
- **Performance Goals**: N/A
- **Constraints**: one tool per API operation; shared capabilities come from the SDK
- **Scale/Scope**: 2 rows

## Constitution Check

- One owner per concept: pass. The connector owns one external system's calls, mappings and tools only.
- Connectors depend on the SDK and are called through arbora: pass.
- No ratchets: pass. The rows add no suppression.

## Project Structure

```text
pyproject.toml  existing
```

## Phase 0: Research

No unknowns. Each row names the code it touches.

## Phase 1: Design

The rows are delivered in place; the caller chain is below.

- **Owner:** this connector owns its name and its start command. The SDK owns `serve` and `build_server`.
- **Cohesion:** the name, the entry point and the console script sit together in `pyproject.toml`.
- **Dependency direction:** the package calls the SDK start command. Nothing in the SDK names this package.
- **Interface depth:** none, the design is concrete code. One console script and one module call replace the second server builder.
- **Special cases:** none. The script and `python -m github_agent` take the same path.
- **State:** none. Starting stores nothing.
- **Environment:** the SDK reads the transport, host and port settings. This change adds none.

## Phase 2: Task approach

`tasks.md` holds one task line per row, producer first.

## Complexity Tracking

None. The constitution check passed.

## Build contract

The repository pre-commit hooks apply: `ruff-format`, `connector-standard`, `secrets`, `tests-fast`. Each row names its proving test. No suppression and no duplicate implementation.

## Production caller chain

1. `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001`: console_script github-mcp -> scion_sdk.cli:serve -> scion_sdk.connector.run -> build_server('github_agent') -> the scion_sdk.connector entry point github_agent::connector (__init__.py).
2. `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002`: github_agent/auth.py::get_client (L117) -> github_agent/github_gql.py::GraphQL (L13) -> execute_gql (L74) -> scion_sdk.transports.graphql.GraphQLClient.execute.
3. `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003`: console_script github-mcp -> scion_sdk.cli:serve -> scion_sdk.connector.run -> build_server('github_agent') -> the scion_sdk.connector entry point github_agent::connector (__init__.py).

## Cross-repo seams

none. The cited owner rows are library capabilities the connector calls in process; spec.md names them.
