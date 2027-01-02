"""Tests that the examples in the skills of the Claude Code plugin run, and that every skill is described."""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from digitalearth.ops.batch import Batch
from digitalearth.web.builders.raster import _LARGE_RASTER_PIXELS

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = sorted(_PLUGIN.glob("skills/*/SKILL.md"))
_PAGES = sorted(_PLUGIN.glob("skills/**/*.md"))
_BLOCK = re.compile(r"(?ms)^```(python|bash)\n(.*?)^```$")
#: The programs whose commands are run. They are next to the Python of the tests.
_PROGRAMS = ("digitalearth", "pyramids")
#: The module that a way to draw needs. It comes with the extra of digitalearth that has the name of the key.
_ENGINES = {"interactive": "geoviews", "web": "maplibre", "3d": "pyvista"}
_BACKEND = re.compile(r"""backend[= ]["']?(interactive|web|3d)\b""")


def _program(name: str) -> str:
    """Return the path of a program of this environment, or its name when only the `PATH` has it."""
    home = Path(sys.executable).parent
    folders = os.pathsep.join(str(folder) for folder in (home, home / "Scripts"))
    return shutil.which(name, path=folders) or name


def _steps(page: Path) -> list[list[str]]:
    """Return the examples of a page as commands. Shell commands of other programs, such as pip, are left out."""
    steps = []
    for language, code in _BLOCK.findall(page.read_text(encoding="utf-8")):
        if language == "python":
            steps.append([sys.executable, "-c", code])
        else:
            lines = code.replace("\\\n", " ").splitlines()
            words = [shlex.split(line, comments=True) for line in lines]
            steps += [
                [_program(name), *rest]
                for name, *rest in filter(None, words)
                if name in _PROGRAMS
            ]
    return steps


def _missing_engines(page: Path) -> list[str]:
    """Return the modules that the examples of a page need and this environment does not have."""
    examples = "\n".join(" ".join(step) for step in _steps(page))
    modules = sorted(_ENGINES[name] for name in set(_BACKEND.findall(examples)))
    return [module for module in modules if importlib.util.find_spec(module) is None]


def test_commands_are_read_from_a_page(tmp_path):
    """Python blocks and the commands of the two programs are read in order, with split lines joined."""
    page = tmp_path / "page.md"
    text = (
        "```bash\npip install x  # left out\ndigitalearth plot a.tif \\\n    -o a.png\n```\n\n"
        "```python\nprint(1)\n```\n\n```\ndigitalearth nothing\n```\n"
    )
    page.write_text(text, encoding="utf-8")
    assert [step[1:] for step in _steps(page)] == [
        ["plot", "a.tif", "-o", "a.png"],
        ["-c", "print(1)\n"],
    ]


def test_the_engine_of_an_example_is_found(tmp_path, monkeypatch):
    """An example that names a way to draw needs its module. A sentence that names one does not."""
    page = tmp_path / "page.md"
    text = (
        "```bash\ndigitalearth plot a.tif --backend 3d\n```\n\n"
        '```python\nquickmap(data, backend="web")\n```\n\nOr `--backend interactive`.\n'
    )
    page.write_text(text, encoding="utf-8")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert _missing_engines(page) == ["maplibre", "pyvista"]


def test_there_are_examples():
    """The test below would pass without any example, so make sure that each skill has one."""
    assert len(_SKILLS) >= 5
    assert [skill.parent.name for skill in _SKILLS if not _steps(skill)] == []


@pytest.mark.parametrize(
    "page", _PAGES, ids=lambda page: f"{page.parent.name}-{page.stem}"
)
def test_the_examples_run(page, tmp_path, monkeypatch):
    """All examples of a page run in order, in one folder with the sample files of the test requests."""
    missing = _missing_engines(page)
    if missing:
        pytest.skip(f"needs {', '.join(missing)}: run it in the environment `all`")
    shutil.copytree(_PLUGIN / "evals" / "files", tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for step in _steps(page):
        done = subprocess.run(
            step,
            cwd=tmp_path,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert done.returncode == 0, f"{step[-1]}\n{done.stderr}"


def test_every_skill_is_documented():
    """The README and the documentation page name every skill."""
    names = {skill.parent.name for skill in _SKILLS}
    assert names
    for page in (_PLUGIN / "README.md", _PLUGIN.parent / "docs/claude-code-plugin.md"):
        text = page.read_text(encoding="utf-8")
        assert {
            name for name in names if f"`/digitalearth:{name}`" not in text
        } == set()


def test_the_skills_name_each_other_correctly():
    """Every "use the ... skill" names a skill of this plugin."""
    names = {skill.parent.name for skill in _SKILLS}
    pages = "\n".join(page.read_text(encoding="utf-8") for page in _PAGES)
    named = set(re.findall(r"`([\w-]+)`\s+skill", pages))
    assert named
    assert named <= names


def test_the_descriptions_are_not_cut():
    """Claude Code cuts a description after 1,536 characters, and all skills of a user share a budget."""
    headers = [skill.read_text(encoding="utf-8").split("---\n")[1] for skill in _SKILLS]
    lengths = [len(yaml.safe_load(header)["description"]) for header in headers]
    assert lengths
    assert max(lengths) <= 1536
    assert sum(lengths) <= 3000


def _skill(name: str) -> str:
    """Return the text of a skill, with each run of spaces and new lines as one space."""
    page = _PLUGIN / "skills" / name / "SKILL.md"
    return " ".join(page.read_text(encoding="utf-8").split())


def test_the_name_of_a_repeated_picture_is_right(tmp_path, monkeypatch):
    """The skill says what the third file is called when its name is taken by the first one."""
    scene = SimpleNamespace(save=lambda path: None, close=lambda: None)
    monkeypatch.setattr(Batch, "render_one", lambda self, item: scene)
    paths = Batch().run(["a/x.tif", "y.tif", "b/x.tif"], tmp_path)
    assert [path.name for path in paths] == ["x.png", "y.png", "x_2.png"]
    skill = _skill("make-many-maps")
    assert (
        "`a/x.tif y.tif b/x.tif`, the picture of the third file is `x_2.png`" in skill
    )


def test_the_limit_of_a_web_map_is_right():
    """The skill names the number of cells above which digitalearth refuses a raster."""
    assert f"more than {_LARGE_RASTER_PIXELS:,} cells" in _skill("make-web-map")


@pytest.mark.parametrize("extra", ["interactive", "web", "3d"])
def test_a_missing_extra_is_known_by_its_command(extra):
    """Some messages name an extra to say that a part is not in it, so the skill looks for the command."""
    command = f"pip install 'digitalearth[{extra}]'"
    source = _PLUGIN.parent / "src" / "digitalearth"
    assert any(
        command in page.read_text(encoding="utf-8") for page in source.rglob("*.py")
    )
    assert f"`{command}`" in _skill("install-digitalearth")


def test_a_part_outside_an_extra_is_named():
    """The skill quotes what digitalearth says when a part is missing that no extra brings."""
    words = "not part of digitalearth[web]"
    export = _PLUGIN.parent / "src" / "digitalearth" / "web" / "output" / "export.py"
    assert words in export.read_text(encoding="utf-8")
    assert f"`{words}`" in _skill("install-digitalearth")
