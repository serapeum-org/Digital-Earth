# digitalearth plugin for Claude Code

Describe the map that you want, and get a picture, a web page or a 3D scene back. The plugin tells
[Claude Code](https://code.claude.com/docs) how to draw it with
[digitalearth](https://github.com/serapeum-org/Digital-Earth), and to look at the result before it reports it.

This is not the plugin that digitalearth is for pyramids, which is the entry point `pyramids.plot_backends`. So the
folder is `claude-plugin/`, and the workflows are called `Claude Plugin - ...`.

## Install

```
/plugin marketplace add serapeum-org/marketplace
/plugin install digitalearth@serapeum
```

This works from the first digitalearth release after 0.21.3. The
[documentation page](https://github.com/serapeum-org/Digital-Earth/blob/main/docs/claude-code-plugin.md) has more on
using and updating it.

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
  evals/<name>/                   one request to Claude per folder, with checks on what it does
  evals/files/                    sample files, for the requests and for the examples of the skills
  tests/                          tests for the version, the examples of the skills, and the requests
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

The tests cannot say whether Claude picks the right skill, or tells the user about a problem. The requests in `evals/`
check that. They cost money, so they are run by hand: see [evals/README.md](evals/README.md).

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

When the release is on PyPI, the `marketplace` job in `.github/workflows/pypi-release.yml` opens a pull request in
[serapeum-org/marketplace](https://github.com/serapeum-org/marketplace) that moves the plugin to the new tag. Users get
the new version once that is merged. The account of the token counts as the author of that pull request, so somebody
else has to approve it.

The job does nothing for a draft release, for a prerelease, and while the marketplace has no entry for digitalearth.
**The first entry is added by hand,** after the first release that has this folder, because it needs the tag:

```json
{
  "name": "digitalearth",
  "description": "Make static, interactive, 3D and web maps of raster and vector data in plain words",
  "source": {
    "source": "git-subdir",
    "url": "https://github.com/serapeum-org/Digital-Earth.git",
    "path": "claude-plugin",
    "ref": "VERSION"
  }
}
```

`git-subdir` fetches only this folder, and not the whole repository. `ref` is a tag and never `main`, or users get
instructions for functions that their version does not have.

## Secrets

Two workflows need a token that GitHub does not provide by itself. Both are secrets of the organization `serapeum-org`,
and this repository can use them already.

| Secret | Used by | Without it |
|---|---|---|
| `MARKETPLACE_TOKEN` | the `marketplace` job in `pypi-release.yml` | the job warns, and the tag is changed by hand |
| `CLAUDE_CODE_OAUTH_TOKEN` | the workflow `Claude Plugin - Evals` | the workflow fails |

The [README of the earthlens plugin][secrets] lists the scope of each token, and how to create and renew it. Never put
a token in a file, an issue or a chat.

[secrets]: https://github.com/serapeum-org/earthlens/blob/ddc5f4b4/plugin/README.md#secrets

## License

GPL-3.0-only, the same as digitalearth.
