"""The package version must name the latest release in CHANGELOG.md.

models.yml refuses to publish a tag that differs from
minillm.__version__, so a forgotten bump fails here first."""

import re
from pathlib import Path

import minillm

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def test_version_matches_latest_changelog_release():
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", CHANGELOG.read_text(), re.M)
    assert released, "CHANGELOG.md has no released version heading"
    assert minillm.__version__ == released[0]
