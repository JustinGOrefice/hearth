"""Terminal interface: an interactive chat, one prompt with -p, or `serve`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import httpx

from . import __version__
from .agent import Agent, AgentUI, context_length
from .config import (
    PERMISSION_MODES,
    Settings,
    candidate_base_urls,
    is_wsl,
    normalize_base_url,
)
from .llm import LemonadeClient, LemonadeError
from .permissions import PermissionPolicy
from .serve import SERVE_HOST, SERVE_PORT, ProxyServer
from .tools import Tool, format_todos

HELP = """\
Commands:
  /help            show this help
  /models          list the models Lemonade has downloaded
  /model NAME      switch model (NPU models end in -NPU)
  /mode MODE       permissions: ask, auto or readonly
  /todos           show the current checklist
  /memory          show what the assistant remembers about you
  /reset           start a new conversation
  /exit            quit (Ctrl-D works too)
Ctrl-C stops the current reply."""

WSL_HINT = """\
Lemonade runs on Windows, and WSL2 cannot reach Windows' localhost by default.
Fix it one of these ways:
  1. Mirrored networking (recommended). Add to C:\\Users\\<you>\\.wslconfig:
         [wsl2]
         networkingMode=mirrored
     then run `wsl --shutdown` from PowerShell and reopen WSL.
  2. Or start Lemonade listening on all interfaces (`lemonade serve --host
     0.0.0.0`) and point Hearth at it with HEARTH_BASE_URL."""


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)


class TerminalUI(AgentUI):
    def __init__(self, out: TextIO | None = None, color: bool | None = None) -> None:
        self.out = out = out or sys.stdout
        if color is None:
            color = out.isatty() and "NO_COLOR" not in os.environ
        self.style = Style(color)
        self._streaming = False
        self._thinking = False

    def _write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def text(self, chunk: str) -> None:
        if self._thinking:
            self._write("\n")
            self._thinking = False
        if not self._streaming:
            chunk = chunk.lstrip("\n")
            if not chunk:
                return
            self._streaming = True
        self._write(chunk)

    def reasoning(self, chunk: str) -> None:
        self._thinking = True
        self._write(self.style.dim(chunk))

    def end_message(self) -> None:
        if self._streaming or self._thinking:
            self._write("\n")
        self._streaming = self._thinking = False

    def tool_start(self, tool: str, summary: str) -> None:
        summary = " ".join(summary.split())
        if len(summary) > 100:
            summary = summary[:97] + "..."
        self._write(self.style.cyan(f"● {tool}") + self.style.dim(f" {summary}") + "\n")

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        lines = result.strip().splitlines() or [""]
        preview = lines[0][:110]
        more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        mark = self.style.dim("  ⎿ ") if ok else self.style.red("  ✗ ")
        self._write(mark + self.style.dim(preview + more) + "\n")

    def confirm(self, tool: Tool, args: dict[str, Any]) -> str:
        detail = args.get("command") if tool.name == "bash" else _describe_args(args)
        self._write(self.style.yellow(f"\nAllow {tool.name}?") + f"\n  {detail}\n")
        try:
            return input("  [y]es / [n]o / [a]lways for this session: ")
        except EOFError:
            return "n"

    def info(self, text: str) -> None:
        self._write(self.style.dim(text) + "\n")

    def error(self, text: str) -> None:
        self._write(self.style.red(text) + "\n")


def _describe_args(args: dict[str, Any]) -> str:
    shown = {
        k: (v if len(str(v)) <= 200 else str(v)[:200] + "...") for k, v in args.items()
    }
    return json.dumps(shown, indent=2).replace("\n", "\n  ")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hearth",
        description="A personal assistant that runs locally on your NPU through Lemonade.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["serve"],
        help="serve: offer the model to editors as an OpenAI-compatible server",
    )
    parser.add_argument("-p", "--prompt", help="answer one prompt and exit")
    parser.add_argument("-m", "--model", help="Lemonade model name")
    parser.add_argument(
        "--base-url", help="Lemonade URL, such as http://localhost:13305"
    )
    parser.add_argument("--mode", choices=PERMISSION_MODES, help="permission mode")
    parser.add_argument("--cwd", type=Path, help="working directory for tools")
    parser.add_argument(
        "--doctor", action="store_true", help="check the setup and exit"
    )
    parser.add_argument(
        "--host", default=SERVE_HOST, help="with serve: address to listen on"
    )
    parser.add_argument(
        "--port", type=int, default=SERVE_PORT, help="with serve: port to listen on"
    )
    parser.add_argument("--version", action="version", version=f"hearth {__version__}")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    if args.base_url:
        settings.base_url = normalize_base_url(args.base_url)
    if args.model:
        settings.model = args.model
    if args.mode:
        settings.permission_mode = args.mode
    return settings


def connect(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> LemonadeClient:
    """Return a client for the first Lemonade URL that answers."""
    urls = [settings.base_url] if settings.base_url else candidate_base_urls()
    errors: list[str] = []
    for url in urls:
        client = LemonadeClient(
            url,
            timeout=settings.request_timeout,
            transport=transport,
            debug_log=settings.debug_log,
        )
        try:
            client.health()
        except LemonadeError as exc:
            client.close()
            errors.append(str(exc))
            continue
        return client
    message = "Could not reach Lemonade Server.\n  " + "\n  ".join(errors)
    if is_wsl() and not settings.base_url:
        message += "\n\n" + WSL_HINT
    raise LemonadeError(message)


def doctor(
    settings: Settings, ui: TerminalUI, transport: httpx.BaseTransport | None = None
) -> int:
    try:
        client = connect(settings, transport)
    except LemonadeError as exc:
        ui.error(str(exc))
        return 1
    with client:
        health = client.health()
        ui.info(f"Lemonade {health.get('version', '?')} at {client.base_url}")
        models = client.list_models()
        npu = [m["id"] for m in models if str(m.get("id", "")).endswith("-NPU")]
        ui.info(f"Downloaded models: {len(models)} ({len(npu)} for the NPU)")
        names = {m.get("id") for m in models}
        if settings.model in names:
            ui.info(f"Model {settings.model}: ready")
            return 0
        ui.error(
            f"Model {settings.model} is not downloaded. Pull it with "
            f"`lemonade pull {settings.model}`, or pick one with --model."
        )
        return 1


def serve(
    settings: Settings,
    ui: TerminalUI,
    host: str = SERVE_HOST,
    port: int = SERVE_PORT,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Run the OpenAI-compatible server until Ctrl-C."""
    try:
        client = connect(settings, transport)
    except LemonadeError as exc:
        ui.error(str(exc))
        return 1
    with client:
        try:
            server = ProxyServer((host, port), client, settings, log=ui.info)
        except OSError as exc:
            ui.error(f"Cannot listen on {host}:{port}: {exc.strerror or exc}")
            return 1
        with server:
            ui.info(
                f"Hearth {__version__} · serving Lemonade at {client.base_url}\n"
                f"Chat Completions URL: {server.url}/chat/completions\n"
                f"Default model: {settings.model} · Ctrl-C to stop"
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                ui.info("")
    return 0


def handle_command(
    line: str, agent: Agent, client: LemonadeClient, ui: TerminalUI
) -> bool:
    """Run a /command. Returns False when the user wants to quit."""
    command, _, arg = line[1:].partition(" ")
    arg = arg.strip()
    if command in {"exit", "quit", "q"}:
        return False
    if command == "help":
        ui.info(HELP)
    elif command == "reset":
        agent.reset()
        ui.info("Started a new conversation.")
    elif command == "models":
        try:
            models = client.list_models()
        except LemonadeError as exc:
            ui.error(str(exc))
            return True
        for model in models:
            mark = "*" if model.get("id") == agent.settings.model else " "
            labels = ", ".join(model.get("labels", []))
            ui.info(f" {mark} {model.get('id')}  [{model.get('recipe', '')}] {labels}")
    elif command == "model":
        if not arg:
            ui.info(f"Current model: {agent.settings.model}")
        else:
            agent.settings.model = arg
            agent.context_tokens = context_length(client, arg)
            ui.info(f"Switched to {arg}. It loads on the next message.")
    elif command == "mode":
        try:
            agent.policy.set_mode(arg)
            agent.settings.permission_mode = arg
            ui.info(f"Permission mode: {arg}")
        except ValueError as exc:
            ui.error(str(exc))
    elif command == "todos":
        ui.info(format_todos(agent.ctx.todos))
    elif command == "memory":
        path = agent.settings.memory_path
        ui.info(
            path.read_text() if path.exists() else f"Nothing remembered yet ({path})."
        )
    else:
        ui.error(f"Unknown command /{command}. Type /help.")
    return True


def _setup_readline(history: Path) -> None:
    try:
        import readline
    except ImportError:  # pragma: no cover - Windows without pyreadline
        return
    history.parent.mkdir(parents=True, exist_ok=True)
    try:
        readline.read_history_file(history)
    except OSError:
        pass
    readline.set_history_length(1000)
    import atexit

    atexit.register(readline.write_history_file, history)


def run_turn(agent: Agent, text: str, ui: TerminalUI) -> str | None:
    try:
        return agent.run(text)
    except KeyboardInterrupt:
        ui.end_message()
        ui.info("(stopped)")
    except LemonadeError as exc:
        ui.end_message()
        ui.error(str(exc))
    return None


def repl(agent: Agent, client: LemonadeClient, ui: TerminalUI) -> int:
    _setup_readline(agent.settings.history_path)
    ui.info(
        f"Hearth {__version__} · {agent.settings.model} · {client.base_url}\n"
        f"Working in {agent.ctx.cwd} · permissions: {agent.policy.mode} · /help for commands"
    )
    prompt = ui.style.bold("\n› ")
    while True:
        try:
            line = input(prompt).strip()
        except EOFError:
            ui.info("")
            return 0
        except KeyboardInterrupt:
            ui.info("")
            continue
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(line, agent, client, ui):
                return 0
            continue
        run_turn(agent, line, ui)
        stats = agent.last_stats
        if stats.completion_tokens:
            ui.info(
                f"[{stats.steps} step{'s' if stats.steps != 1 else ''}, "
                f"{stats.tool_calls} tool call{'s' if stats.tool_calls != 1 else ''}, "
                f"{stats.prompt_tokens} in / {stats.completion_tokens} out tokens]"
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ui = TerminalUI()
    try:
        settings = build_settings(args)
    except ValueError as exc:
        ui.error(str(exc))
        return 2
    if args.doctor:
        return doctor(settings, ui)
    if args.command == "serve":
        return serve(settings, ui, args.host, args.port)
    try:
        client = connect(settings)
    except LemonadeError as exc:
        ui.error(str(exc))
        return 1
    with client:
        policy = PermissionPolicy(mode=settings.permission_mode, confirm=ui.confirm)
        agent = Agent(
            client=client,
            settings=settings,
            policy=policy,
            cwd=(args.cwd or Path.cwd()),
            ui=ui,
            context_tokens=context_length(client, settings.model),
        )
        if args.prompt:
            reply = run_turn(agent, args.prompt, ui)
            return 0 if reply is not None else 1
        return repl(agent, client, ui)


if __name__ == "__main__":
    sys.exit(main())
