"""What GitHub provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)

DECLARATION = ConnectorDeclaration(
    title="GitHub",
    capabilities=(
        CapabilityClaim(id="git", tool="github_get_branch"),
        CapabilityClaim(id="ci", tool="github_get_workflows"),
    ),
)
