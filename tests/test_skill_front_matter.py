"""Every packaged skill has a front matter the knowledge engine accepts."""

from pathlib import Path

import pytest

import github_agent

SKILLS = sorted((Path(github_agent.__file__).parent / "skills").glob("*/SKILL.md"))


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R024")
@pytest.mark.parametrize("skill", SKILLS, ids=lambda path: path.parent.name)
def test_the_front_matter_names_the_skill_in_plain_text(skill) -> None:
    text = skill.read_text()
    assert text.startswith("---\n")
    front = text.removeprefix("---\n").partition("\n---\n")[0]
    assert front != text.removeprefix("---\n"), "the front matter has no end"
    assert [line for line in front.splitlines() if set(line) & set("&*!{}")] == []
    assert f"name: {skill.parent.name}" in front.splitlines()
    assert "description:" in front


@pytest.mark.spec("CONN-GITHUB-AGENT-CONNECTOR-CONTENT-R024")
def test_the_package_has_skills() -> None:
    assert len(SKILLS) > 10
