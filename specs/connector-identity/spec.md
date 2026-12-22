# CONN-GITHUB-AGENT-CONNECTOR-IDENTITY — The connector is filed under its fleet name

Part: conn.infra.github-agent — github-agent

Owner: github-agent. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `PIPE-GATES-R010`.

## Purpose and user stories

The engine and arbora list a connector's tools and ingest under its fleet name. This connector's fleet name is `github-mcp`.

## Why a new spec

The specs of this repository were read; none owns this capability. This spec states it for this connector only.

## Scope and interfaces

In scope: the rows of [requirements.md](requirements.md). Out of scope: the SDK modules and the engine, which own the shared capabilities.

## User Scenarios & Testing

### User Story 1 - The connector is filed under its fleet name (Priority: P1)

The engine and arbora list a connector's tools and ingest under its fleet name. This connector's fleet name is `github-mcp`.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` (fleet name) is exercised, **Then** every connector name in the package is `github-mcp`.
2. **Given** the connector is configured, **When** the behaviour of row `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002` (shared graphql client) is exercised, **Then** graphQL calls use the shared client with the GitHub endpoint, bearer header and TLS profile.

### Edge Cases

- If `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` is not met, its proving test fails: fleet name.
- If `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002` is not met, its proving test fails: shared graphql client.

## Requirements

- **FR-001**: Fleet name. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001`.
- **FR-002**: Shared GraphQL client. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002`.
- **FR-003**: One start path. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003`.

## Success Criteria

- **SC-001**: Every connector name in the package is `github-mcp`. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001`.
- **SC-002**: GraphQL calls use the shared client with the GitHub endpoint, bearer header and TLS profile. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002`.
- **SC-003**: The started server serves every declared tool. Rows: `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003`.

## Overlap check

Considered: `gitlab-api` (the same work on another forge, with its own API, credentials and identifiers) and `repository-manager` (local checkouts and worktrees, no forge records). Neither serves GitHub, so this connector does.

## Cross-connector use cases

Each question joins by the value of a property that both sides serve. No link contract carries these joins today, so a query compares the values itself.

### CQ-1 — Is the container image of this connector the one that runs?

Classes: the connector `github-mcp` here, `Image` from `portainer-agent`, the image records of `dockerhub-api`.

- Join keys: the image repository name, `imageName` in `portainer-agent` and `repository` in `dockerhub-api`.
- OWL: `Stack` and the running service reach the image through `runsImage`.
- SHACL: an image record carries one repository name.
- UQL: match the images with the repository name of this connector and return those that no running stack uses.

### CQ-2 — Which monitor watches this connector?

Classes: the connector `github-mcp` here, `UptimeMonitor` from `uptime-kuma-agent`.

- Join keys: the host of the served address of the connector and the host of `monitorUrl`.
- OWL: `monitorUrl` belongs to `UptimeMonitor`.
- SHACL: a monitor carries one `monitorUrl`.
- UQL: match the monitors by host and return the connector when there is none.

### CQ-3 — Which workloads run this connector, and in which namespace?

Classes: the connector `github-mcp` here, the workloads of `container-manager-mcp`.

- Join keys: `imageRepository` of the workload and the image repository name of this connector.
- OWL: a workload reaches its namespace through `runsInNamespace`.
- SHACL: a workload runs in one namespace.
- UQL: match the workloads by `imageRepository` and return each with its namespace.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R002` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-GITHUB-AGENT-CONNECTOR-IDENTITY-R003` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
