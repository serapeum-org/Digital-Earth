---
name: install-digitalearth
description: >-
  Check, install or upgrade digitalearth, the Python package that draws maps, and the extra that its
  interactive, web or 3D maps need. Use when the user wants to install or update digitalearth, when the
  `digitalearth` command or module is not found, or when a map fails with `No module named 'pyvista'` or with a
  message that says `pip install 'digitalearth[web]'`, `[interactive]` or `[3d]`.
---

# Install or upgrade digitalearth

The package is `digitalearth`, in one word. Its repository is called Digital-Earth, and PyPI has no `digital-earth`.

- **Ask before you install, upgrade or create anything**, and name the command. Go on without asking only if the user
  already said that you may install what you need.
- Never install into the system Python. Never use `sudo`, `--user` or `--break-system-packages`.
- Do not draw the map with another package because digitalearth is missing.

## 1. Find the environment

Take the first one that the project has, and use the same one for every later command:

1. **A uv project:** it has `uv.lock`.
    - With a `.venv`: `uv run --no-sync digitalearth ...`.
    - With its environment in another folder, which `VIRTUAL_ENV` names: `uv run --active --no-sync digitalearth ...`.
      Add `--active` to `uv add` as well.
    - With neither, digitalearth is not installed. Do not look with `uv run`, because that creates a `.venv`, and
      without `--no-sync` it installs the whole project.
2. **A pixi project:** it has `pixi.toml`, or `[tool.pixi]` in `pyproject.toml`. Use
   `pixi run --as-is digitalearth ...`, which installs nothing.
3. **`.venv` or `venv`** in the project folder. Call its programs by their path: `.venv/bin/digitalearth`, or
   `.venv\Scripts\digitalearth.exe` on Windows.
4. **The active environment,** if `VIRTUAL_ENV` or `CONDA_PREFIX` is set. Do not use conda's `base`.

## 2. Check what is there

```bash
digitalearth --help
```

```python
import digitalearth

print(digitalearth.__version__)
```

| Message | What to do |
|---|---|
| `No module named 'digitalearth'`, or the command is not found | Install digitalearth |
| A version older than `version` in the `plugin.json` of this plugin | Tell the user, and offer to upgrade |
| `No module named 'pyvista'`, or `pip install 'digitalearth[3d]'` | Install the extra `3d` |
| `pip install 'digitalearth[web]'` | Install the extra `web` |
| `pip install 'digitalearth[interactive]'` | Install the extra `interactive` |
| A part is `not part of digitalearth[web]`, such as a browser | The extra is there. Do not install it again |

The `plugin.json` is `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json`. A digitalearth that is older than the plugin
may not have what these skills describe.

Do not run the `pip install` of a message as it is. Use the command of step 4 for this project.

An extra is there when Python can import its module: `pyvista` for `3d`, `maplibre` for `web`, and `geoviews` for
`interactive`.

## 3. Check Python

digitalearth needs Python 3.11 or newer: `python --version`. If there is none, or only an older one, offer
[uv](https://docs.astral.sh/uv/getting-started/installation/), which brings its own Python, or link the
[Python downloads](https://www.python.org/downloads/). Let the user install either of them.

## 4. Ask, then install

Take the first row that fits:

| The project has | Command |
|---|---|
| `uv.lock` | `uv add digitalearth` |
| `pixi.toml`, or `[tool.pixi]` in `pyproject.toml` | `pixi add --pypi digitalearth` |
| `.venv`, `venv` or an active environment, and uv | `uv pip install --python .venv --upgrade digitalearth` |
| The same, without uv | `.venv/bin/python -m pip install --upgrade digitalearth` |
| No environment, or only conda's `base` | `uv venv --python 3.12`, and then as for `.venv` |

`.venv` stands for the folder of the environment, here and in step 1: write `venv` or the path in `VIRTUAL_ENV` or
`CONDA_PREFIX` where it has another name.

- **Do not install into the `.venv` of a uv project directly.** The next `uv sync` removes it again.
- **A pixi project needs Python first.** Without it, the command fails with `no Python interpreter found`. Run
  `pixi add python` before it.
- Without uv, `python3 -m venv .venv` makes the environment.
- **With an extra:** write `"digitalearth[web]"` in place of `digitalearth`. There are three: `interactive`, `web` and
  `3d`. They are large, so add only the one that this request needs.
- **To upgrade in a uv project:** `uv add --upgrade-package digitalearth digitalearth`. With pixi:
  `pixi upgrade digitalearth`.
- It takes about 600 MB on disk, without an extra.

## 5. Check again

Repeat step 2. Then tell the user the version, and which environment has it. If this was part of a request for a map,
go on with that request.
