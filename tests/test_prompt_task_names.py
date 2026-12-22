"""Every packaged prompt is a blueprint the pack build and the knowledge engine accept."""

from pathlib import Path

import pytest
from scion_sdk.artifacts.prompt_blueprint import blueprint_from_source

import github_agent

PROMPTS = sorted((Path(github_agent.__file__).parent / "prompts").glob("*.json"))


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R025")
@pytest.mark.parametrize("prompt", PROMPTS, ids=lambda path: path.stem)
def test_the_pack_build_accepts_the_prompt(prompt) -> None:
    document = blueprint_from_source(
        prompt.stem, prompt, connector="github-mcp", existing=()
    )
    assert document["task"] == prompt.stem


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R025")
def test_the_package_has_prompts() -> None:
    assert len(PROMPTS) == 4
