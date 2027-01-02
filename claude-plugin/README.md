# digitalearth plugin for Claude Code

Describe the map that you want, and get a picture, a web page or a 3D scene back. The plugin tells
[Claude Code](https://code.claude.com/docs) how to draw it with
[digitalearth](https://github.com/serapeum-org/Digital-Earth), and to look at the result before it reports it.

This is not the plugin that digitalearth is for pyramids, which is the entry point `pyramids.plot_backends`. So the
folder is `claude-plugin/`, and the workflows are called `Claude Plugin - ...`.

## Requirements

- Claude Code
- Python 3.11 or newer, with a digitalearth at least as new as the plugin
- For interactive, web and 3D maps, the extra of digitalearth with the same name

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./claude-plugin
```

`pixi run` gives Claude the digitalearth of the same checkout. The skills describe that one, and it can be ahead of the
last release. The plugin is loaded for that session only. Then ask for a map, for example:

> Make a map of `acc4000.tif` in its own projection.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/digitalearth:install-digitalearth` | Finds, installs or upgrades digitalearth, and the extra for a way to draw |
| `/digitalearth:make-map` | Makes one picture of a raster or vector file, and checks it |
| `/digitalearth:make-many-maps` | Makes the same map for many files, and a gallery page |
| `/digitalearth:make-web-map` | Makes a page to pan, zoom and share |
| `/digitalearth:make-3d-scene` | Makes a 3D scene of terrain, raised polygons or points |

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  skills/<name>/SKILL.md          one folder per skill, each with its instructions
  evals/files/                    sample files, which the examples of the skills are run on
  tests/                          tests for the version, and for the examples of the skills
```

The folder is at the top of the repository and not in `src/`, so it is in neither the wheel nor the sdist.

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e dev pytest claude-plugin/tests
```

The first command checks the format and costs nothing. It can name a missing icon, which only matters for Anthropic's
own plugin directory and does not change the result.

The tests run every example of a skill in order, in a folder with the sample files, like a user who follows the steps.
An example for a web map or a 3D scene needs more than the environment `dev` has, and is skipped there. The environment
`all` has everything:

```bash
pixi run -e all pytest claude-plugin/tests
```

On Linux without a screen, start that command with `xvfb-run -a`. The tests run in their own workflow,
`.github/workflows/claude-plugin.yml`, and not in the test suite of the package.

## Write a skill

- **One skill per job.** Claude reads only the descriptions at first, and opens a skill when a request fits one.
- **The description decides whether the skill starts.** Name what users say, such as file types and tasks, and say
  what the skill is not for. Claude Code cuts a description after 1,536 characters, and all of them together should
  stay below 3,000.
- **Examples that run.** Use the sample files, and give a block the language `bash` or `python`. A block without a
  language is not run.
- **Name the traps, not every option.** Point to `--help` for the rest.
- **Say exactly when to ask, and how to check the result.**

## Release

The plugin is released together with digitalearth and has the same version number. commitizen writes it to
`.claude-plugin/plugin.json` when it bumps the version in `pyproject.toml`, because `version_files` in
`[tool.commitizen]` names the manifest. Claude Code offers an update when that version changes.

## License

GPL-3.0-only, the same as digitalearth.
