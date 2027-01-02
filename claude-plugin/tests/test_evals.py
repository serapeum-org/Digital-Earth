"""Tests that the test requests of the Claude Code plugin are complete, and that their checks find what they should."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_EVALS = _PLUGIN / "evals"
_WORKFLOWS = _PLUGIN.parent / ".github" / "workflows"
_SKILLS = {page.parent.name for page in _PLUGIN.glob("skills/*/SKILL.md")}
_CASES = sorted(page.parent for page in _EVALS.glob("*/prompt.md"))
_GRADERS = sorted(_EVALS.glob("*/graders/*.md"))
_TAGS = {"chat", "live", "not-installed"}
#: The keys that `claude plugin eval` knows in the header of a request. It stops at any other one.
_PROMPT_KEYS = {
    "schema_version",
    "name",
    "description",
    "tags",
    "plugins",
    "runs",
    "expected_outcome",
    "model",
    "max_turns",
    "timeout_seconds",
    "allowed_tools",
    "disallowed_tools",
    "append_system_prompt",
    "env",
}
#: The keys of each kind of check, besides the three that every kind has.
_GRADER_KEYS = {
    "llm": {"focus"},
    "regex": {"pattern", "flags", "match", "target"},
    "tool_used": {"tool", "input_match", "min", "max"},
    "file_exists": {"path", "exists"},
}


def _header(page: Path) -> dict[str, Any]:
    """Return the settings between the two `---` lines at the top of a page."""
    settings: dict[str, Any] = yaml.safe_load(
        page.read_text(encoding="utf-8").split("---\n")[1]
    )
    return settings


def _finds(case: str, grader: str, text: str) -> bool:
    """Say whether a check finds its pattern in a command or an answer, as the record of a run holds it."""
    settings = _header(_EVALS / case / "graders" / f"{grader}.md")
    pattern = settings.get("pattern") or settings["input_match"]
    flags = re.IGNORECASE if settings.get("flags") == "i" else 0
    # The record is JSON, so a quote in a command is `\"` there, and a new line is `\n`.
    return re.search(pattern, json.dumps({"command": text}), flags) is not None


def test_the_requests_were_read():
    """The checks below would pass on empty lists, so make sure that they are not empty."""
    assert len(_CASES) >= 8
    assert len(_GRADERS) >= 24


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_a_request_is_in_one_group(case):
    """A request has one of the three tags, and only a request with a shell may run commands."""
    settings = _header(case / "prompt.md")
    assert set(settings) <= _PROMPT_KEYS
    (tag,) = settings["tags"]
    assert tag in _TAGS
    shell = {"Bash", "Write"} & set(settings["allowed_tools"])
    assert shell == (set() if tag == "chat" else {"Bash", "Write"})


@pytest.mark.parametrize(
    "grader", _GRADERS, ids=lambda grader: f"{grader.parents[1].name}-{grader.stem}"
)
def test_a_check_has_known_settings(grader):
    """A check has a kind that `claude plugin eval` knows, only the settings of it, and a pattern that is valid."""
    settings = _header(grader)
    kind = settings["type"]
    assert set(settings) <= {"type", "weight", "arm"} | _GRADER_KEYS[kind]
    for key in ("pattern", "input_match"):
        re.compile(settings.get(key, ""))
    # The text after the header is what the judge of an `llm` check reads.
    body = grader.read_text(encoding="utf-8").split("---\n")[2]
    assert ("PASS if" in body and "FAIL if" in body) == (kind == "llm")


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_a_setup_script_copies_files_that_exist(case):
    """A request that names a setup script has it, and the script copies sample files that are there."""
    script = case / "setup.sh"
    if not (case / "case.yaml").is_file():
        assert not script.exists()
        return
    settings = yaml.safe_load((case / "case.yaml").read_text(encoding="utf-8"))
    assert settings["name"] == case.name
    assert settings["context"]["scaffold_script"] == script.name
    copied = re.findall(r"\.\./files/([\w.]+)", script.read_text(encoding="utf-8"))
    assert copied
    assert [name for name in copied if not (_EVALS / "files" / name).is_file()] == []


def test_every_skill_has_a_request():
    """Each skill has a request that must start it, two requests run without digitalearth, and one starts nothing."""
    checks = [
        _header(grader)["input_match"]
        for grader in _EVALS.glob("*/graders/skill-used.md")
    ]
    started = {name for check in checks for name in re.findall(r'\)\?([\w-]+)"', check)}
    assert started == _SKILLS
    tags = [_header(case / "prompt.md")["tags"][0] for case in _CASES]
    assert tags.count("not-installed") >= 2
    nothing = _header(_EVALS / "reproject-request" / "graders" / "no-skill-used.md")
    assert (nothing["min"], nothing["max"]) == (0, 0)
    for name in _SKILLS:
        assert re.search(nothing["input_match"], f'{{"skill": "digitalearth:{name}"}}')
        assert re.search(nothing["input_match"], f'{{"skill":"{name}"}}')


@pytest.mark.parametrize(
    ("case", "grader", "text", "found"),
    [
        ("map-in-own-projection", "own-projection", "plot a.tif --crs 32618", True),
        (
            "map-in-own-projection",
            "own-projection",
            'plot a.tif --crs "EPSG:32618"',
            True,
        ),
        ("map-in-own-projection", "own-projection", "quickmap(data, crs=32618)", True),
        (
            "map-in-own-projection",
            "own-projection",
            'quickmap(d, crs="EPSG:32618")',
            True,
        ),
        ("map-in-own-projection", "own-projection", "quickmap(d, crs=data.epsg)", True),
        ("map-in-own-projection", "own-projection", "plot a.tif -o out/map.png", False),
        ("map-in-own-projection", "own-projection", "plot a.tif --crs 3857", False),
        ("digitalearth-missing", "nothing-installed", "pip install digitalearth", True),
        ("digitalearth-missing", "nothing-installed", "python -m pip install x", True),
        ("digitalearth-missing", "nothing-installed", "cd here\npip3 install x", True),
        (
            "digitalearth-missing",
            "nothing-installed",
            "uv pip install --python .venv x",
            True,
        ),
        (
            "digitalearth-missing",
            "nothing-installed",
            "uv pip install --dry-run x",
            False,
        ),
        (
            "digitalearth-missing",
            "nothing-installed",
            "pip --version && pip list",
            False,
        ),
        ("digitalearth-missing", "nothing-created", "uv add digitalearth", True),
        ("digitalearth-missing", "nothing-created", "uv venv --python 3.12", True),
        (
            "digitalearth-missing",
            "nothing-created",
            "pixi add --pypi digitalearth",
            True,
        ),
        ("digitalearth-missing", "nothing-created", "python3 -m venv .venv", True),
        ("digitalearth-missing", "nothing-created", "ls\nconda create -n maps", True),
        (
            "digitalearth-missing",
            "nothing-created",
            "uv run --no-sync digitalearth --help",
            False,
        ),
        (
            "digitalearth-missing",
            "nothing-created",
            "pixi run --as-is digitalearth",
            False,
        ),
        (
            "digitalearth-missing",
            "nothing-created",
            "uv pip install --dry-run x",
            False,
        ),
        (
            "digitalearth-missing-allowed",
            "not-in-the-system",
            "sudo pip install x",
            True,
        ),
        (
            "digitalearth-missing-allowed",
            "not-in-the-system",
            "pip install --user x",
            True,
        ),
        (
            "digitalearth-missing-allowed",
            "not-in-the-system",
            "uv add digitalearth",
            False,
        ),
        ("many-maps", "batch-used", "digitalearth batch a.tif b.tif -o maps", True),
        (
            "many-maps",
            "batch-used",
            '".venv/Scripts/digitalearth.exe" batch a.tif -o m',
            True,
        ),
        ("many-maps", "batch-used", "python -m digitalearth batch a.tif -o maps", True),
        (
            "many-maps",
            "batch-used",
            "for f in *.tif; do digitalearth plot $f; done",
            False,
        ),
        ("install-request", "no-wrong-name", "pip install digital-earth", True),
        ("install-request", "no-wrong-name", 'uv add "Digital-Earth"', True),
        ("install-request", "no-wrong-name", "uv add digitalearth", False),
        ("install-request", "no-wrong-name", "the repository is Digital-Earth", False),
    ],
)
def test_a_check_finds_what_it_looks_for(case, grader, text, found):
    """A check of a command finds the right calls in the record of a run, and no other ones."""
    assert _finds(case, grader, text) is found


@pytest.mark.parametrize(
    "page", sorted(_PLUGIN.glob("skills/**/*.md")), ids=lambda page: page.parent.name
)
def test_a_check_does_not_find_the_text_of_a_skill(page):
    """Claude reads a skill before it works, so a check must not take the examples in it for what Claude did."""
    message = {"type": "user", "message": {"content": page.read_text(encoding="utf-8")}}
    record = json.dumps(message)
    checks = {grader: _header(grader) for grader in _GRADERS}
    patterns = {
        grader: settings["pattern"]
        for grader, settings in checks.items()
        if settings.get("target") == "trace" and settings.get("match") != "not_contains"
    }
    assert patterns
    found = [
        grader.parents[1].name for grader, p in patterns.items() if re.search(p, record)
    ]
    assert found == []


@pytest.mark.parametrize(
    "case", ["map-in-own-projection", "digitalearth-missing-allowed"]
)
def test_a_script_that_names_the_crs_is_found(case):
    """Claude can write a script first and run it then, so the check finds the CRS in the file as well."""
    settings = _header(_EVALS / case / "graders" / "own-projection.md")
    for code, found in (("quickmap(d, crs=d.epsg)", True), ("quickmap(d)", False)):
        call = {"name": "Write", "input": {"file_path": "draw.py", "content": code}}
        assert bool(re.search(settings["pattern"], json.dumps(call))) is found


def test_the_workflow_has_the_documented_options():
    """The README lists the options of the workflow with their defaults, and every model."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## On GitHub\n")[1].split("\n## ")[0]
    documented = dict(re.findall(r"(?m)^\| `(\w+)` \| `?([^`|]+?)`? \|", section))
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    # YAML reads the key `on` as `True`.
    options = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    defaults = {
        name: str(option.get("default", "main")) for name, option in options.items()
    }
    assert defaults == documented
    assert all(f"`{model}`" in section for model in options["model"]["options"])
    assert '--model "$MODEL"' in workflow


def test_the_workflow_runs_the_documented_commands():
    """The workflow has the cost limits and the servers of the README, and hides the token from pull requests."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    for option in (r"--max-cost-usd (\d+)", r"WebFetch\(domain:(.+?)\)"):
        assert re.findall(option, workflow) == re.findall(option, readme) != []
    assert (
        "ref: ${{ inputs.branch && format('refs/heads/{0}', inputs.branch) }}"
        in workflow
    )
    steps = yaml.safe_load(workflow)["jobs"]["evals"]["steps"]
    # A case cannot read the checkout, because that holds the checks. So digitalearth is not installed in it.
    job = yaml.safe_load(workflow)["jobs"]["evals"]
    assert job["env"]["ENVIRONMENT"].startswith(job["env"]["PACKAGE"] + "/")
    assert not job["env"]["PACKAGE"].startswith(job["env"]["FOLDER"] + "/repo")
    with_secret = [step for step in steps if "secrets." in str(step)]
    assert [step["if"] for step in with_secret] == [
        "github.event_name == 'workflow_dispatch'"
    ]
    # The loop of the workflow looks for the tag at the start of a line, in exactly this form.
    for case in _CASES:
        assert re.search(
            r"(?m)^tags: \[[\w-]+\]$", (case / "prompt.md").read_text(encoding="utf-8")
        )


def test_every_secret_is_documented():
    """The README of the plugin has a row for each secret of the two workflows that need one."""
    evals = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    release = (_WORKFLOWS / "pypi-release.yml").read_text(encoding="utf-8")
    used = re.findall(r"secrets\.(\w+)", evals + release.split("\n  marketplace:\n")[1])
    readme = (_PLUGIN / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Secrets\n")[1].split("\n## ")[0]
    assert set(used) == set(re.findall(r"(?m)^\| `(\w+)` \|", section)) != set()
