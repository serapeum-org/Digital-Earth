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
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

from digitalearth import quickmap
from digitalearth.ops.batch import Batch
from digitalearth.web.builders import raster

_PLUGIN = Path(__file__).resolve().parents[1]
_FILES = _PLUGIN / "evals" / "files"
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
    shutil.copytree(_FILES, tmp_path, dirs_exist_ok=True)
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


def test_the_limit_of_a_web_map_is_right(monkeypatch):
    """The skill names the limit, and says that the cells are counted after the conversion of the raster."""
    skill = _skill("make-web-map")
    assert f"more than {raster._LARGE_RASTER_PIXELS:,} cells is refused" in skill
    assert "counted after the conversion" in skill
    pytest.importorskip("maplibre")
    monkeypatch.setattr(raster, "_LARGE_RASTER_PIXELS", 0)
    data = Dataset.read_file(_FILES / "dem.tif").spatial.to_crs(3857)
    with pytest.raises(ValueError, match=r"a \d+-pixel band") as refusal:
        quickmap(data, backend="web")
    assert f"a {data.rows * data.columns}-pixel band" not in str(refusal.value)


def test_a_netcdf_file_needs_its_own_reader():
    """`variable=` is refused for the reader of a GeoTIFF, so the skill opens a NetCDF file with another one."""
    path = _FILES / "daily_rain.nc"
    with pytest.raises(ValueError, match="selects a NetCDF"):
        quickmap(Dataset.read_file(path), variable="precipitation", crs=4326)
    assert NetCDF.read_file(path).variable_names == ["precipitation"]
    skill = _skill("make-map")
    assert "pyramids nc info daily_rain.nc" in skill
    assert 'NetCDF.read_file("daily_rain.nc")' in skill


def test_raised_polygons_need_a_crs_in_metres():
    """In degrees, a building is far higher than it is wide, so the skill names a CRS in metres."""
    skill = _skill("make-3d-scene")
    assert "Raised polygons need a CRS in metres" in skill
    assert 'column="height", crs=32631' in skill
    pytest.importorskip("pyvista")
    buildings = FeatureCollection.read_file(_FILES / "buildings.geojson")
    sizes = {}
    for crs in (4326, 32631):
        scene = quickmap(
            buildings, backend="3d", off_screen=True, column="height", crs=crs
        )
        west, east, _, _, low, high = scene.plotter.bounds
        sizes[crs] = ((east - west) / (high - low), high - low)
        scene.close()
    assert sizes[4326][0] < 0.001
    assert sizes[32631][0] > 1
    with pytest.raises(TypeError, match="z_exaggeration"):
        quickmap(
            buildings, backend="3d", off_screen=True, column="height", z_exaggeration=5
        )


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
