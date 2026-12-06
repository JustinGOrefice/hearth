# Hearth

A personal assistant that runs entirely on your own computer. It chats in the
terminal, reads and edits files, runs commands, fetches web pages, keeps a
checklist and remembers your preferences, using a local model on an AMD Ryzen AI
NPU served by [Lemonade Server](https://lemonade-server.ai). Nothing leaves the
machine unless you ask it to fetch a URL.

## Quick start

1. Install Lemonade Server on Windows and download an NPU model. The default is
   `Qwen3.5-4B-NPU` (see [Choosing a model](#choosing-a-model)):
    ```powershell
    lemonade pull Qwen3.5-4B-NPU
    ```

2. From WSL, let Linux reach Lemonade on Windows' `localhost`. Add this to
   `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown` in PowerShell and
   reopen WSL:
    ```ini
    [wsl2]
    networkingMode=mirrored
    ```
   (Skip this step if you run Hearth natively on Windows.)

3. Install and check the setup:
    ```bash
    uv sync
    uv run hearth --doctor
    ```

4. Start chatting:
    ```bash
    uv run hearth                      # interactive
    uv run hearth -p "summarize README.md"   # one prompt, then exit
    ```
   To use the model from VS Code's chat instead, see [In VS Code](#in-vs-code).

## Using it

Type a request in plain language. Tool calls show as `● tool summary`, with a
one-line result underneath.

| Command | What it does |
|---|---|
| `/models` | list downloaded Lemonade models |
| `/model NAME` | switch model (NPU models end in `-NPU`) |
| `/mode ask\|auto\|readonly` | change permissions |
| `/todos` | show the current checklist |
| `/memory` | show what it remembers about you |
| `/reset` | start a new conversation |
| `/exit` | quit (Ctrl-D also works; Ctrl-C stops a reply) |

**Permissions.** In `ask` mode (the default), reads run freely. File writes,
commands that can change things, web requests and saving to memory ask first:
answer `y`, `n`, or `a` to allow that tool for the rest of the session. For
`bash`, `a` covers one program (or one subcommand, such as `git commit`), and
never a command that chains, pipes, redirects or nests others. `auto` runs
everything; `readonly` refuses all changes. Commands such as `rm -rf /` or
`mkfs` are always blocked, but that list is a last-resort safety net, not a
sandbox: use `auto` only in folders you can afford to lose.

**Project instructions.** If the working folder has a `HEARTH.md`,
`AGENTS.md` or `CLAUDE.md`, the first one found goes into the system prompt.

**Memory.** Facts saved with the `remember` tool live in
`~/.hearth/memory.md` and load in every session. Edit or delete the file
freely.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `HEARTH_BASE_URL` | probe `localhost:13305`, then the Windows host | Lemonade URL |
| `HEARTH_MODEL` | `Qwen3.5-4B-NPU` | model to use |
| `HEARTH_PERMISSION_MODE` | `ask` | `ask`, `auto` or `readonly` |
| `HEARTH_TEMPERATURE` | `0` | sampling temperature |
| `HEARTH_MAX_TOKENS` | `2048` | reply length limit |
| `HEARTH_HOME` | `~/.hearth` | memory and history |
| `HEARTH_DEBUG_LOG` | off | file to record raw requests and streams |

Flags `--model`, `--base-url`, `--mode` and `--cwd` override these.

### Notes on the NPU

Measured on a Ryzen AI 9 365 with `Qwen3-4B-Instruct-2507-NPU`: about 450
tokens/s prefill and 10 tokens/s generation, so a multi-step task takes a
minute or so. Lemonade's NPU backend has some quirks the client handles:

- It streams tool calls as `<tool_call>` text before the structured call, so
  that text is hidden.
- It sends the structured call after `finish_reason`, so streams are read
  through to `[DONE]`.
- It repeats the last token in the final chunk, which the client removes.
- Models write tool calls in different formats: JSON in `<tool_call>` (Qwen3),
  XML-style `<function=...>` (Qwen3.5) or OpenAI's Harmony (gpt-oss). The
  client reads all three, and moves streamed `</think>` thinking out of the
  reply.
- It drops tool calls from earlier assistant messages, which gpt-oss's chat
  template rejects, so for gpt-oss the history is sent with tool results as
  plain messages.
- Large models need the current NPU driver. With a May 2025 driver, Phi-4 and
  gpt-oss-20b failed to load with "Not enough video memory".

Temperature defaults to 0. In testing, the model made real tool calls 9 of 9
times at 0, and 6 of 9 at 0.3. Small models also sometimes say "Let me read the
file" and stop; the agent nudges them to continue, at most twice per request.

### Choosing a model

`hearth-bench` runs the assistant on ten tasks, each in a scratch folder: finding
files, searching code, reading config, arithmetic over JSON, explaining a
script, fixing a bug, a multi-file rename and creating a file. On a Ryzen AI 9
365 with 32 GB of RAM (each task three times, 15-step limit):

| Model | Passed | Median s per task | Notes |
|---|---|---|---|
| `Qwen3.5-4B-NPU` (default) | 27/30 | 33–41 | misses some bug fixes and renames |
| `gpt-oss-20b-NPU` | 25/30 | 59 | never finished the rename; needs ~15 GB free |
| `Qwen3-4B-Instruct-2507-NPU` | 18/30 | 30 | does sums in its head, won't read some files |

Times vary with whatever else the machine is doing, so treat them as rough.

`Phi-4-NPU` can't be used: its chat template has no tool support. Run the
benchmark yourself with `uv run hearth-bench` (`--list` shows the tasks, `-m`
picks models, `--report` compares saved runs), and switch models with
`/model`.

### In VS Code

`hearth serve` offers the model to any editor that speaks OpenAI's Chat
Completions API. It sits between the editor and Lemonade and cleans up the NPU
stream (see [Notes on the NPU](#notes-on-the-npu)), so the editor gets plain
text, thinking kept apart as `reasoning_content`, and structured tool calls.

```bash
uv run hearth serve      # prints the URL to give the editor
```

To add it to VS Code's chat, which needs no GitHub sign-in or Copilot plan:

1. Run **Chat: Manage Language Models** from the Command Palette.
2. Choose **Add Models**, then **Custom Endpoint**. Enter a group name, a
   display name and any API key (it is not checked), and pick the **Chat
   Completions** API type.
3. In the `chatLanguageModels.json` that opens, make the model entry look like
   this and save:
    ```json
    {
      "id": "Qwen3.5-4B-NPU",
      "name": "Qwen3.5 4B (NPU)",
      "url": "http://localhost:13315/v1/chat/completions",
      "toolCalling": true,
      "vision": false,
      "maxInputTokens": 30720,
      "maxOutputTokens": 2048
    }
    ```
4. Pick the model in the chat's model picker.

`id` is the Lemonade model name. The two token limits must add up to no more
than the model's context window; 30720 + 2048 is the 32,768 Hearth assumes when
Lemonade does not report one. A request that sets no temperature or token limit
gets `HEARTH_TEMPERATURE` and `HEARTH_MAX_TOKENS`.

The editor runs its own agent loop and tools, so Hearth's tools, permissions,
memory and nudges are not used, and the benchmark results above do not carry
over. Expect plain chat to work better than agent work: an editor's prompt and
tool list are much larger than Hearth's, and the NPU reads them at a few hundred
tokens a second.

`--port` and `--host` change where it listens (default `127.0.0.1:13315`). It
checks no API key, so anything that can reach that address can use the model.

## Project structure

```
src/hearth/
├── cli.py           # terminal interface, slash commands, --doctor
├── agent.py         # agent loop, context trimming, nudges
├── llm.py           # Lemonade streaming client and NPU stream fixes
├── serve.py         # hearth serve: OpenAI-compatible server for editors
├── tools.py         # bash, files, glob, grep, web_fetch, todos, memory
├── permissions.py   # ask / auto / readonly policy
├── prompt.py        # system prompt, project instructions, memory
└── config.py        # settings and Lemonade discovery
src/mnist_classifier/  # the original MNIST example (optional)
```

## The MNIST example

The original TensorFlow MNIST classifier is still here as an optional extra:

```bash
uv sync --extra mnist
uv run mnist-train
```

Its tests are skipped when TensorFlow isn't installed.

## Development

Install development dependencies:
```bash
uv sync --dev
```

GitHub Actions runs linting, formatting, type checks, and tests with an 80%
coverage minimum on pull requests and pushes to `main`.

Install the Git hooks:
```bash
uv run pre-commit install
```

Run all pre-commit checks manually:
```bash
uv run pre-commit run --all-files
```

Run linting:
```bash
uv run ruff check .
```

Check formatting:
```bash
uv run ruff format --check .
```

Run type checks:
```bash
uv run mypy
```

Run tests:
```bash
uv run pytest
```

Run tests with coverage:
```bash
uv run pytest --cov=hearth --cov-report=term-missing --cov-fail-under=80
```

Run specific test file:
```bash
uv run pytest tests/test_assistant_agent.py
```

Run tests excluding slow tests:
```bash
uv run pytest -m "not slow"
```

## Security

GitHub Actions runs CodeQL analysis and audits the locked Python dependencies on
pushes, pull requests, and weekly. Pull requests also receive a dependency
review, and Dependabot checks Python and GitHub Actions dependencies weekly.

For private repositories, enable GitHub Code Security for CodeQL and the
dependency graph for Dependabot and dependency review in the repository's
security settings. Enable Dependabot alerts and security updates there as well
if you want automatic pull requests for vulnerable dependencies.
