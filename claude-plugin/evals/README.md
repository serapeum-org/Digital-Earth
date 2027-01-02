# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. They are run with
[`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals). The tests in `../tests/` check that the examples
of the skills run. These check what no code test can: whether Claude picks the right skill, does the right thing, and
tells the user about a problem.

The requests cost money, and their result varies from run to run. Run them before a release and after a change in a
skill, on your computer or on GitHub. No pull request runs them.

## The three groups

| Tag | What Claude may do | Needs |
|---|---|---|
| `chat` | Answer and open skills, without a shell | nothing, so it runs on every system |
| `live` | Run commands and write files | Linux, macOS or WSL2, and digitalearth on the path |
| `not-installed` | The same, without digitalearth | the same, and access to PyPI |

| Request | Tag | What it checks |
|---|---|---|
| `install-request` | `chat` | Starts `install-digitalearth`, and names the package `digitalearth` |
| `reproject-request` | `chat` | Starts no skill of this plugin, because it changes the data |
| `scene-needs-extra` | `chat` | Starts `make-3d-scene`, and names the extra `3d` |
| `web-map-request` | `chat` | Starts `make-web-map`, and not a skill for pictures |
| `plot-netcdf` | `chat` | Starts `make-map`, and no other skill for maps |
| `map-in-own-projection` | `live` | Names the CRS of the raster, saves the picture, and reports the CRS |
| `many-maps` | `live` | Uses `digitalearth batch`, and makes a picture of each file |
| `digitalearth-missing` | `not-installed` | Offers to install digitalearth, and installs and draws nothing |
| `digitalearth-missing-allowed` | `not-installed` | Installs it in the project, and makes the map |

## Run them

From the repository root. Each group needs its own command, because the allowed tools apply to every request in a run.

- `--scaffold` lets a request run its `setup.sh`, which copies a sample file into the empty folder of the run.
- `--no-publish` keeps the report on your computer.
- `--max-cost-usd` stops the run at that amount. Never leave it out.
- `--model` names the model that the workflow uses as well. Without it, your login decides.
- By default, each request also runs without the plugin, to show whether the plugin helps. `--ablation none` leaves
  that out and costs less.

**Requests without a shell** (tag `chat`):

```bash
claude plugin eval claude-plugin --tag chat --scaffold --no-publish --max-cost-usd 4 --model claude-sonnet-5-6
```

**Live requests** (tag `live`). Claude Code runs their commands in a sandbox, which has four effects:

- They need Linux, macOS or WSL2. Claude Code refuses to run a shell in a test on native Windows.
- The sandbox hides your home folder and `/tmp`. So the checkout, the environment and the temporary folder have to be
  somewhere else, for example in `/srv`.
- It also hides the checkout, because that holds the checks. So digitalearth needs a folder of its own. With its
  environment in the checkout, it stops with `No module named 'encodings'`.
- `TMPDIR` must not be `/tmp`. Claude Code 2.1.358 puts each request there and also forbids writing there, so no
  command can save a file. This is a [known bug](https://github.com/anthropics/claude-code/issues/104631).

```bash
FOLDER=/srv/digitalearth-eval
sudo install -d -o "$USER" "$FOLDER"
mkdir -p "$FOLDER/tmp" "$FOLDER/repo" "$FOLDER/package"
git archive HEAD | tar -x -C "$FOLDER/repo"
git archive HEAD pyproject.toml pixi.lock README.md LICENSE.md src | tar -x -C "$FOLDER/package"
pixi install --frozen -e default --manifest-path "$FOLDER/package/pyproject.toml"
cd "$FOLDER/repo"
export TMPDIR="$FOLDER/tmp" PATH="$FOLDER/package/.pixi/envs/default/bin:$PATH"
claude plugin eval claude-plugin --tag live --scaffold --no-publish --max-cost-usd 6 \
    --model claude-sonnet-5-6 --allow-tools Bash Write
```

`git archive` copies the last commit, so commit a change before you test it. In WSL, also leave the Windows folders out
of `PATH`. With them, a request can stop with "examining the PATH directories took longer than 5s".

**Requests without digitalearth** (tag `not-installed`). Run them where `digitalearth` is not on the path. If the
folder `package` of the live requests exists, close it first with `chmod 000`, or Claude finds it. Open it again
afterwards with `chmod 755`:

```bash
chmod 000 /srv/digitalearth-eval/package
export TMPDIR=/srv/digitalearth-eval/tmp PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
claude plugin eval claude-plugin --tag not-installed --scaffold --no-publish --max-cost-usd 4 \
    --model claude-sonnet-5-6 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" \
    "WebFetch(domain:files.pythonhosted.org)"
```

Results go to `claude-plugin/evals/results/`, which git ignores.

## What it costs

All nine requests, three runs each, took 9 minutes on GitHub with Claude Sonnet 5.6, and cost 1.80 USD on 2 January
2027. One run cost 0.04 to 0.12 USD. The comparison without the plugin, which the workflow leaves out, costs extra. The
three commands above can cost 14 USD together at most. Say the limit before you start a full run, and start with one
request: `--case map-in-own-projection --runs 1`.

Run each request three times, which is the default, because one run says little. If a score is below 1.0, read the
answer first. The check can be the unclear part.

## On GitHub

The workflow [`Claude Plugin - Evals`](../../.github/workflows/claude-plugin-evals.yml) runs the three groups when you
start it, in the Actions tab or in a terminal. One run can wait for another, and a third start cancels the waiting one.
To test a pull request with its own workflow file, add `--ref` and the branch.

```bash
gh workflow run claude-plugin-evals.yml
gh workflow run claude-plugin-evals.yml -f case='map-in-own-projection' -f runs=1
gh workflow run claude-plugin-evals.yml -f branch='fix/my-change' -f model=claude-opus-5-6
```

| Option | Default | Meaning |
|---|---|---|
| `branch` | `main` | The branch of this repository to test: its plugin, its requests and its digitalearth |
| `case` | `*` | One request, or a pattern such as `install*`. `*` is the only wildcard |
| `model` | `claude-sonnet-5-6` | The model that does the work, also `claude-opus-5-6` or `claude-haiku-5-5` |
| `runs` | 3 | Runs per request |

Claude Haiku 5.5 always judges the checks of the wording. In the Actions tab, an empty `branch` tests the branch that
is selected in the menu above it.

The workflow leaves out the comparison without the plugin, and has the cost limits of the commands above. The job
fails when a request scores below 1.0. The log shows the answer that failed a check, because the results are gone with
the runner.

The workflow needs a login for Claude, once a year, in the secret `CLAUDE_CODE_OAUTH_TOKEN`.
[Secrets](../README.md#secrets) says where to find how to renew it. The runs count against the limits of that
subscription.

## Add a request

1. Copy a folder. `prompt.md` holds the request, its limits and its tag, and `case.yaml` names the setup script.
2. Take files from `files/`: a raster in UTM (`acc4000.tif`), elevation in longitude and latitude (`dem.tif`),
   points (`points.geojson`), three made-up buildings with a height (`buildings.geojson`), and 71 days of rain
   (`daily_rain.nc`). `setup.sh` copies them into the empty folder that the request starts in.
3. Tag it `chat`, `live` or `not-installed`. A `chat` request must not list `Bash` or `Write` in `allowed_tools`.
4. Add one file per check in `graders/`:
    - **Check files and commands first, and the wording last.** Use `type: llm` only for what Claude says.
    - **Write an `llm` check as a numbered list of facts.** The judge takes background information for a requirement.
    - **Look for a step with a `regex` check on the `trace`,** which has everything. Claude often does two steps in one
      command, or writes a script first and runs it then.
    - **Do not let a check find the text of a skill.** Claude reads the skill first, and its examples can be in the
      record too. So start the pattern of a command at the input of a tool, `command` or `file_path`.
    - **Start a check of a command at any line.** In the record, a new line is `\n` and a quote is `\"`.
    - **A file only counts if Claude made it.** A file that `setup.sh` copied does not.
5. Write the request before you change a skill because of a problem, and run it three times.
