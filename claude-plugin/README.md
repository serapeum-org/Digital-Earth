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
| `/digitalearth:make-map` | Makes one picture of a raster or vector file, and checks it |

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  skills/<name>/SKILL.md          one folder per skill, each with its instructions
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

## Release

The plugin is released together with digitalearth and has the same version number. commitizen writes it to
`.claude-plugin/plugin.json` when it bumps the version in `pyproject.toml`, because `version_files` in
`[tool.commitizen]` names the manifest. Claude Code offers an update when that version changes.

## License

GPL-3.0-only, the same as digitalearth.
