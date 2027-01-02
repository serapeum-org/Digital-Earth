# Claude Code plugin

The digitalearth plugin for [Claude Code](https://code.claude.com/docs) lets you ask for a map in plain words. You name
a file and say what the map should show. Claude draws it with digitalearth, looks at the picture, and tells you what it
shows.

!!! note "Needs a release after 0.21.3"
    The plugin is not part of digitalearth 0.21.3 or older, so the commands under "Install" only work with a later
    release.

## What you need

- Claude Code
- Python 3.11 or newer. If digitalearth is missing or older than the plugin, Claude offers to install or upgrade it in
  the environment of your project
- For interactive, web and 3D maps, the extra of digitalearth with that name. Claude names it, and asks before it
  installs it

## Install

Run these two commands in Claude Code:

```
/plugin marketplace add serapeum-org/marketplace
/plugin install digitalearth@serapeum
```

Then run `/reload-plugins`, or start a new session.

## Try it without installing

Get the folder of the plugin at the version of digitalearth that you have installed. `pip show digitalearth` prints it.
Then start Claude Code in your own project folder:

```bash
git clone --depth 1 --branch VERSION --filter=blob:none --sparse https://github.com/serapeum-org/Digital-Earth.git
git -C Digital-Earth sparse-checkout set claude-plugin
claude --plugin-dir Digital-Earth/claude-plugin
```

Replace `VERSION` with that number, so that the plugin matches your digitalearth. The first two commands fetch about
3 MB, and not the whole repository. The plugin is loaded for that session only, and nothing is installed.

## Your first request

Put a raster or vector file in a folder, such as a GeoTIFF or a GeoJSON, start Claude Code there, and ask:

> Make a map of acc4000.tif in its own projection.

Claude reads the coordinate reference system of the file, draws the map in it, and opens the picture before it answers.
The answer says where the picture is, and which projection, colours and range of values it shows.

You can be less exact. These also work:

> Make a map of every GeoTIFF in this folder.

> Make a web map of stations.geojson that I can send to a colleague.

> Show dem.tif as 3D terrain.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/digitalearth:install-digitalearth` | Finds, installs or upgrades digitalearth, and the extra for a way to draw |
| `/digitalearth:make-map` | Makes one picture of a raster or vector file, and checks it |
| `/digitalearth:make-many-maps` | Makes the same map for many files, and a gallery page |
| `/digitalearth:make-web-map` | Makes a page to pan, zoom and share |
| `/digitalearth:make-3d-scene` | Makes a 3D scene of terrain, raised polygons or points |

The plugin draws data as it is. To change a file first, for example to reproject or to clip it, use
[pyramids](https://github.com/serapeum-org/pyramids-core).

## When Claude asks first

- **Before it installs** digitalearth or one of its extras. It names the command.
- **Before it replaces** a picture or a page that exists.
- **Before a basemap or coastlines,** because they need the network.
- **When a file has several bands or variables,** and you named none.

## Check the result

Claude looks at a picture before it reports it, but it can still choose something that does not fit your purpose. Three
things often surprise people:

- **The projection.** Without a named one, digitalearth draws a picture in Web Mercator, also for data in another
  projection. The plugin names the projection of the data, and the answer says which one the map is in.
- **A web page needs the network when it is opened.** The page holds your data. The program that shows it and the map
  in the background are loaded each time. Claude cannot look at a web page, and says so.
- **The heights of a 3D scene are stretched.** At the true scale, most terrain looks flat. The answer names the factor.

## Update

Run these two commands in a terminal, then `/reload-plugins` in Claude Code:

```bash
claude plugin marketplace update serapeum
claude plugin update digitalearth@serapeum
```

An update does not come by itself. Claude Code can get it for you, but that is off by default for this marketplace. To
turn it on, run `/plugin`, go to the **Marketplaces** tab, select `serapeum` and turn auto-update on.

A plugin loaded with `--plugin-dir` is read from your copy of the repository. After you upgrade digitalearth, get a new
copy at the new version.

Keep digitalearth up to date as well. The plugin has the same version number as the digitalearth release it was written
for.

## For maintainers

The release of the plugin and its test requests on GitHub need two tokens, `MARKETPLACE_TOKEN` and
`CLAUDE_CODE_OAUTH_TOKEN`. The
[README of the plugin](https://github.com/serapeum-org/Digital-Earth/blob/main/claude-plugin/README.md#secrets) says
what each one is for.

## Problems

For a wrong answer from the plugin, [open an issue](https://github.com/serapeum-org/Digital-Earth/issues) with your
request and Claude's reply.
