"""`hearth serve`: an OpenAI-compatible server in front of Lemonade.

An editor such as VS Code can chat with any server that speaks OpenAI's Chat
Completions API, but pointed straight at Lemonade's NPU backend it gets the raw
stream: tool calls written as text, thinking mixed into the reply, a repeated
last token. This server hands each request to ``LemonadeClient`` and answers
with a standard stream: thinking in ``reasoning_content``, the reply in
``content``, and each tool call as a structured ``tool_calls`` entry with its
own id.

Only the model is shared. The editor runs its own agent loop and tools, so
Hearth's tools, permissions, memory and nudges play no part.
"""

from __future__ import annotations

import json
import re
import select
import socket
import time
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .config import Settings
from .llm import REPETITION, Completion, LemonadeClient, LemonadeError

SERVE_HOST = "127.0.0.1"
SERVE_PORT = 13315
# Request fields Lemonade documents, passed on unchanged. The model, messages,
# tools, token limit and temperature are handled one by one; anything else an
# editor sends is left out.
PASSED_OPTIONS = (
    "stop",
    "top_p",
    "top_k",
    "seed",
    "repeat_penalty",
    "frequency_penalty",
    "tool_choice",
    "response_format",
    "enable_thinking",
    "thinking",
)
# /v1/models, Lemonade's /api/v1/models and a bare /models all name one route.
_VERSION_PREFIX = re.compile(r"^(/api)?(/v\d+)?(?=/)")


class BadRequest(ValueError):
    """The request is not one this server can answer."""


class ClientGone(Exception):
    """The editor closed the connection, as it does when the user stops a reply."""


def chat_arguments(body: Any, settings: Settings) -> dict[str, Any]:
    """The ``LemonadeClient.chat`` arguments for a Chat Completions request."""
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a list with at least one message")
    model = body.get("model") or settings.model
    if not isinstance(model, str):
        raise BadRequest("model must be a string")
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
    temperature = body.get("temperature")
    tools = body.get("tools")
    return {
        "messages": [plain_message(message) for message in messages],
        "model": model,
        "tools": tools if isinstance(tools, list) and tools else None,
        "max_tokens": (
            max_tokens if isinstance(max_tokens, int) else settings.max_tokens
        ),
        "temperature": (
            temperature
            if isinstance(temperature, int | float)
            else settings.temperature
        ),
        # Lemonade's NPU backend repeats the last token when streaming.
        "repair_final_chunk": model.endswith("-NPU"),
        "options": {
            key: body[key] for key in PASSED_OPTIONS if body.get(key) is not None
        },
    }


def plain_message(message: Any) -> dict[str, Any]:
    """A message with its text as one string, the form Hearth itself sends.

    Editors may send the text as a list of parts, or as null beside tool
    calls. A list that holds anything but text, such as an image, is kept.
    """
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        raise BadRequest("each message must be an object with a role")
    content = message.get("content")
    if content is None:
        return {**message, "content": ""}
    if isinstance(content, list) and all(_is_text_part(part) for part in content):
        return {**message, "content": "\n".join(part["text"] for part in content)}
    return message


def _is_text_part(part: Any) -> bool:
    return (
        isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def finish_reason(completion: Completion) -> str:
    if completion.tool_calls:
        return "tool_calls"  # the NPU backend reports "stop" for these
    if completion.finish_reason == REPETITION:
        return "length"  # cut off, which is what "length" tells a client
    return completion.finish_reason or "stop"


def usage_counts(completion: Completion) -> dict[str, Any] | None:
    """Token counts as Lemonade gave them, with the total filled in."""
    if not completion.usage:
        return None
    usage = dict(completion.usage)
    usage.setdefault(
        "total_tokens",
        int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
    )
    return usage


def completion_body(completion: Completion, model: str) -> dict[str, Any]:
    """A whole reply, for a request that did not ask for a stream."""
    message: dict[str, Any] = {"role": "assistant", "content": completion.content}
    if completion.reasoning:
        message["reasoning_content"] = completion.reasoning
    if completion.tool_calls:
        message["content"] = completion.content or None
        message["tool_calls"] = [call.to_message() for call in completion.tool_calls]
    body: dict[str, Any] = {
        "id": _new_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason(completion),
            }
        ],
    }
    if usage := usage_counts(completion):
        body["usage"] = usage
    return body


def _new_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


class ChunkStream:
    """Sends a reply as Chat Completions chunks while it arrives."""

    def __init__(self, send: Callable[[dict[str, Any]], None], model: str) -> None:
        self._send = send
        self._base = {
            "id": _new_id(),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }
        self._opened = False  # the first chunk, which names the role, has gone
        self._answering = False  # the reply's first visible text has gone

    def reasoning(self, text: str) -> None:
        self._delta({"reasoning_content": text})

    def text(self, text: str) -> None:
        if not self._answering:
            text = text.lstrip()  # such as the blank lines after </think>
            if not text:
                return
            self._answering = True
        self._delta({"content": text})

    def finish(self, completion: Completion, include_usage: bool) -> None:
        """Send the tool calls, why the reply ended and the token counts."""
        if not self._answering and completion.content:
            # None of the reply streamed as its answer, as when thinking never
            # reached </think>: send it now, so that the reply is not empty.
            self.text(completion.content)
        for index, call in enumerate(completion.tool_calls):
            self._delta({"tool_calls": [{"index": index, **call.to_message()}]})
        self._delta({}, finish_reason(completion))
        if include_usage and (usage := usage_counts(completion)):
            self._send({**self._base, "choices": [], "usage": usage})

    def _delta(self, delta: dict[str, Any], finish: str | None = None) -> None:
        if not self._opened:
            delta = {"role": "assistant", **delta}
            self._opened = True
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        self._send({**self._base, "choices": [choice]})


class ProxyServer(ThreadingHTTPServer):
    """Serves Lemonade's models to OpenAI-compatible clients, one thread each."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        client: LemonadeClient,
        settings: Settings,
        log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(address, _Handler)
        self.client = client
        self.settings = settings
        self.log = log or (lambda line: None)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}/v1"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ProxyServer
    _streaming = False  # this request's event stream has started

    def do_GET(self) -> None:  # noqa: N802 - the name http.server looks for
        self._answer(self._get)

    def do_POST(self) -> None:  # noqa: N802 - the name http.server looks for
        self._answer(self._post)

    def _answer(self, respond: Callable[[], None]) -> None:
        """Run one request; whatever goes wrong, the editor is told."""
        self._streaming = False
        try:
            try:
                respond()
            except ClientGone:
                raise
            except BadRequest as exc:
                self._fail(400, str(exc), "invalid_request_error")
            except LemonadeError as exc:
                self._fail(502, str(exc), "upstream_error")
            except Exception as exc:  # noqa: BLE001 - a bug must not hang the editor
                self._fail(500, f"{type(exc).__name__}: {exc}", "server_error")
        except ClientGone:
            self.close_connection = True
            self.server.log("  the client stopped the reply")

    def _get(self) -> None:
        if self._route() != "/models":
            self._fail(404, f"There is no GET {self.path} here.", "not_found")
            return
        models = self.server.client.list_models()
        self._json(200, {"object": "list", "data": models})

    def _post(self) -> None:
        # Read the body even for an unknown path, so that it is not taken for
        # the next request on this connection.
        body = self._body()
        if self._route() != "/chat/completions":
            self._fail(404, f"There is no POST {self.path} here.", "not_found")
            return
        self._chat(body)

    def _chat(self, body: Any) -> None:
        arguments = chat_arguments(body, self.server.settings)
        client, model = self.server.client, arguments["model"]
        if body.get("stream"):
            stream = ChunkStream(self._event, model)
            completion = client.chat(
                **arguments,
                on_text=stream.text,
                on_reasoning=stream.reasoning,
                on_event=self._check_client,
            )
            options = body.get("stream_options")
            stream.finish(
                completion,
                isinstance(options, dict) and bool(options.get("include_usage")),
            )
            self._event("[DONE]")
            self._end_events()
        else:
            completion = client.chat(**arguments, on_event=self._check_client)
            self._json(200, completion_body(completion, model))
        calls = len(completion.tool_calls)
        self.server.log(
            f"  {model}: {completion.usage.get('prompt_tokens', '?')} in / "
            f"{completion.usage.get('completion_tokens', '?')} out tokens, "
            f"{calls} tool call{'s' if calls != 1 else ''}"
        )

    # -- reading ---------------------------------------------------------------

    def _route(self) -> str:
        path = urlsplit(self.path).path.rstrip("/")
        return _VERSION_PREFIX.sub("", path)

    def _body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", ""))
            if length < 0:
                raise ValueError
        except ValueError:
            # Where the body ends is unknown, so whatever follows on this
            # connection cannot be read as the next request.
            self.close_connection = True
            raise BadRequest("the request needs a Content-Length header") from None
        try:
            return json.loads(self.rfile.read(length))
        except ValueError as exc:  # bad UTF-8 or bad JSON
            raise BadRequest("the request body is not valid JSON") from exc

    def _check_client(self) -> None:
        """Raise ClientGone once the editor has closed the connection.

        Tool calls and Harmony thinking are hidden, so nothing is written
        while the model produces them, and a write is otherwise the only way
        to learn that nobody is reading. A closed connection reads as empty.
        So does one whose client has only finished sending, which HTTP clients
        do not do while they wait for a reply.
        """
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                raise ClientGone
        except OSError as exc:
            raise ClientGone from exc

    # -- writing ---------------------------------------------------------------

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError as exc:
            raise ClientGone from exc

    def _fail(self, status: int, message: str, kind: str) -> None:
        """Report an error: as the response, or in a stream that has started."""
        if status >= 500:
            self.server.log(f"  {message}")
        error = {"error": {"message": message, "type": kind}}
        if not self._streaming:
            self._json(status, error)
            return
        # The status line has gone, so the error ends the stream, with no
        # [DONE] after it: the way Lemonade reports one mid-stream.
        self._event(error)
        self._end_events()

    def _event(self, payload: dict[str, Any] | str) -> None:
        """Send one server-sent event, opening the stream at the first."""
        data = payload if isinstance(payload, str) else json.dumps(payload)
        try:
            if not self._streaming:
                self._streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            self._write_chunk(f"data: {data}\n\n".encode())
        except OSError as exc:
            raise ClientGone from exc

    def _end_events(self) -> None:
        try:
            self._write_chunk(b"")  # the empty chunk that ends a chunked body
        except OSError as exc:
            raise ClientGone from exc

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%X\r\n%b\r\n" % (len(data), data))
        self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # The request line is the client's text: keep its control characters
        # out of the terminal.
        line = format % args
        self.server.log("".join(c if c.isprintable() else "?" for c in line))
