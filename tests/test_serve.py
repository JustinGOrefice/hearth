"""Tests for `hearth serve`, replaying streams shaped like real NPU output."""

import http.client
import io
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from hearth import cli
from hearth.config import Settings
from hearth.llm import LemonadeClient
from hearth.serve import BadRequest, ProxyServer, chat_arguments, plain_message

Handler = Callable[[httpx.Request], httpx.Response]


def sse(*chunks: dict | str) -> bytes:
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode()


def delta(finish_reason=None, **fields) -> dict:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


# The shape Lemonade's NPU backend streams for Qwen3-4B: the raw tag text as
# content, "stop" before the structured call, the id "-" and a repeated tag.
NPU_TOOL_STREAM = sse(
    delta(content="Let me look.\n<tool_call>"),
    delta(content='\n{"name": "bash", "arguments": {"command": "ls /tmp"}}\n'),
    delta(content="</tool_call>"),
    delta(content="</tool_call>", finish_reason="stop"),
    delta(
        tool_calls=[
            {
                "index": 0,
                "id": "-",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"ls /tmp"}'},
            }
        ]
    ),
    {
        "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
        "usage": {"prompt_tokens": 154, "completion_tokens": 21},
    },
    "[DONE]",
)

# Qwen3.5-4B: thinking as content up to </think>, then an XML-style call that
# Lemonade never turns into a structured one.
QWEN35_TOOL_STREAM = sse(
    delta(content="I should use glob to find the files.\n</think>\n\n"),
    delta(content="<tool_call>\n<function=glob>\n<parameter=pattern>\n"),
    delta(
        content="tests/test_*.py\n</parameter>\n</function>\n</tool_call>\n",
        finish_reason="stop",
    ),
    "[DONE]",
)

QWEN35_ANSWER_STREAM = sse(
    delta(content="The port is in config.toml.\n</th"),
    delta(content="ink>\n\nIt listens"),
    delta(content=" on 8417"),
    delta(content="..", finish_reason="stop"),  # the NPU repeats the last token
    "[DONE]",
)


def lemonade(chat: bytes | Handler = b"", seen: list[dict] | None = None) -> Handler:
    """A stand-in for Lemonade that answers chat requests with one stream."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "version": "2026.49.0"})
        if path.endswith("/models"):
            return httpx.Response(
                200, json={"object": "list", "data": [{"id": "Qwen3.5-4B-NPU"}]}
            )
        if seen is not None:
            seen.append(json.loads(request.content))
        if callable(chat):
            return chat(request)
        return httpx.Response(200, content=chat)

    return handler


@pytest.fixture
def serve() -> Iterator[Callable[..., httpx.Client]]:
    """Start a proxy in front of a fake Lemonade; returns a client for it."""
    cleanup: list[Callable[[], None]] = []

    def start(handler: Handler, log: list[str] | None = None) -> httpx.Client:
        upstream = LemonadeClient(
            "http://lemonade.test/v1", transport=httpx.MockTransport(handler)
        )
        server = ProxyServer(
            ("127.0.0.1", 0),
            upstream,
            Settings(base_url="http://lemonade.test/v1"),
            log=log.append if log is not None else None,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        client = httpx.Client(base_url=server.url, trust_env=False, timeout=10)
        cleanup.extend(
            [client.close, server.shutdown, server.server_close, upstream.close]
        )
        return client

    yield start
    for step in cleanup:
        step()


def events(response: httpx.Response) -> list[Any]:
    """The payloads of a server-sent event stream, parsed except for [DONE]."""
    assert response.headers["content-type"] == "text/event-stream"
    payloads = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


def deltas(chunks: list[Any], field: str) -> list[Any]:
    return [
        choice["delta"][field]
        for chunk in chunks
        if isinstance(chunk, dict)
        for choice in chunk["choices"]
        if field in choice["delta"]
    ]


def ask(client: httpx.Client, **fields: Any) -> httpx.Response:
    body = {"model": "Qwen3-4B-Instruct-2507-NPU", "messages": [{"role": "user"}]}
    body["messages"][0]["content"] = "hi"  # type: ignore[index]
    return client.post("/chat/completions", json={**body, **fields})


# -- streaming ----------------------------------------------------------------------


def test_npu_tool_call_becomes_a_standard_streamed_call(serve) -> None:
    log: list[str] = []
    client = serve(lemonade(NPU_TOOL_STREAM), log)

    chunks = events(ask(client, stream=True, stream_options={"include_usage": True}))

    assert chunks[-1] == "[DONE]"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert len({chunk["id"] for chunk in chunks[:-1]}) == 1
    # The raw tag text never reaches the editor.
    assert "".join(deltas(chunks, "content")) == "Let me look.\n"
    ((call,),) = deltas(chunks, "tool_calls")
    assert call["index"] == 0 and call["type"] == "function"
    assert call["id"].startswith("call_")
    assert call["function"] == {"name": "bash", "arguments": '{"command":"ls /tmp"}'}
    finishes = [c["choices"][0]["finish_reason"] for c in chunks[:-2]]
    assert finishes[-1] == "tool_calls" and set(finishes[:-1]) == {None}
    assert chunks[-2] == {
        **{k: chunks[0][k] for k in ("id", "object", "created", "model")},
        "choices": [],
        "usage": {"prompt_tokens": 154, "completion_tokens": 21, "total_tokens": 175},
    }
    assert any("154 in / 21 out tokens, 1 tool call" in line for line in log)


def test_usage_is_only_streamed_when_asked_for(serve) -> None:
    chunks = events(ask(serve(lemonade(NPU_TOOL_STREAM)), stream=True))
    assert all("usage" not in chunk for chunk in chunks[:-1])


def test_qwen35_text_only_call_and_thinking(serve) -> None:
    chunks = events(
        ask(serve(lemonade(QWEN35_TOOL_STREAM)), model="Qwen3.5-4B-NPU", stream=True)
    )

    assert "".join(deltas(chunks, "reasoning_content")) == (
        "I should use glob to find the files.\n"
    )
    assert deltas(chunks, "content") == []
    ((call,),) = deltas(chunks, "tool_calls")
    assert call["function"]["name"] == "glob"
    assert json.loads(call["function"]["arguments"]) == {"pattern": "tests/test_*.py"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_qwen35_answer_streams_without_thinking_or_the_repeated_token(serve) -> None:
    chunks = events(
        ask(serve(lemonade(QWEN35_ANSWER_STREAM)), model="Qwen3.5-4B-NPU", stream=True)
    )

    assert "".join(deltas(chunks, "reasoning_content")) == (
        "The port is in config.toml.\n"
    )
    # No </think>, no blank lines before the answer, and one full stop.
    assert deltas(chunks, "content") == ["It listens", " on 8417", "."]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


def test_thinking_that_never_closes_is_sent_as_the_reply(serve) -> None:
    derailed = sse(
        delta(content="Now I'll rename it using edit_file."),
        delta(content="\nuser\n\nuser\nuser", finish_reason="stop"),
    )
    chunks = events(ask(serve(lemonade(derailed)), model="Qwen3.5-4B-NPU", stream=True))
    assert "".join(deltas(chunks, "reasoning_content")).startswith("Now I'll rename")
    # The editor would otherwise get a reply with no text at all.
    assert deltas(chunks, "content") == ["Now I'll rename it using edit_file."]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


def test_a_looping_reply_ends_as_cut_off(serve) -> None:
    looping = sse(delta(content="Now I need to update api.py."), *[
        delta(content="\nuser\n") for _ in range(400)
    ])  # fmt: skip
    chunks = events(ask(serve(lemonade(looping)), stream=True))
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert len("".join(deltas(chunks, "content"))) < 1500


# -- whole replies ------------------------------------------------------------------


def test_reply_without_streaming(serve) -> None:
    client = serve(lemonade(QWEN35_TOOL_STREAM))

    body = ask(client, model="Qwen3.5-4B-NPU").json()

    assert body["object"] == "chat.completion" and body["model"] == "Qwen3.5-4B-NPU"
    (choice,) = body["choices"]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["role"] == "assistant" and message["content"] is None
    assert message["reasoning_content"] == "I should use glob to find the files."
    assert message["tool_calls"][0]["function"]["name"] == "glob"
    assert "usage" not in body  # this stream reported none

    answer = ask(serve(lemonade(QWEN35_ANSWER_STREAM)), model="Qwen3.5-4B-NPU").json()
    assert answer["choices"][0]["message"]["content"] == "It listens on 8417."
    assert answer["choices"][0]["finish_reason"] == "stop"


def test_models_are_listed_under_any_version_prefix(serve) -> None:
    client = serve(lemonade())
    expected = {"object": "list", "data": [{"id": "Qwen3.5-4B-NPU"}]}
    assert client.get("/models").json() == expected
    root = str(client.base_url).removesuffix("/v1/")
    assert client.get(f"{root}/api/v1/models/").json() == expected
    assert client.get(f"{root}/models").json() == expected


# -- what Lemonade is sent ----------------------------------------------------------


def test_request_is_sent_the_way_hearth_sends_its_own(serve) -> None:
    seen: list[dict] = []
    client = serve(lemonade(sse(delta(content="ok"), "[DONE]"), seen))
    tool = {"type": "function", "function": {"name": "glob", "parameters": {}}}

    response = client.post(
        "/chat/completions",
        json={
            "model": "Qwen3.5-4B-NPU",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are an assistant."},
                        {"type": "text", "text": "Be brief."},
                    ],
                },
                {"role": "user", "content": "list the tests"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "glob", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
            ],
            "tools": [tool],
            "max_completion_tokens": 512,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop": ["\n\n"],
            "tool_choice": "auto",
            "n": 1,
            "parallel_tool_calls": True,
            "stream_options": {"include_usage": True},
            "user": "someone",
        },
    )

    assert response.status_code == 200
    (sent,) = seen
    assert sent["messages"][0]["content"] == "You are an assistant.\nBe brief."
    assert sent["messages"][2]["content"] == ""
    assert sent["messages"][2]["tool_calls"][0]["id"] == "call_1"
    del sent["messages"]
    assert sent == {
        "model": "Qwen3.5-4B-NPU",
        "tools": [tool],
        "max_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "stop": ["\n\n"],
        "tool_choice": "auto",
        "stream": True,  # always, so that the stream can be cleaned up
    }


def test_request_defaults_come_from_the_settings() -> None:
    settings = Settings(model="gpt-oss-20b-NPU", max_tokens=1024, temperature=0.0)
    arguments = chat_arguments(
        {"messages": [{"role": "user", "content": "x"}]}, settings
    )
    assert arguments["model"] == "gpt-oss-20b-NPU"
    assert (arguments["max_tokens"], arguments["temperature"]) == (1024, 0.0)
    assert arguments["tools"] is None and arguments["options"] == {}
    assert arguments["repair_final_chunk"] is True

    other = chat_arguments(
        {"model": "Qwen3-0.6B-GGUF", "messages": [{"role": "user"}], "tools": []},
        settings,
    )
    assert other["repair_final_chunk"] is False and other["tools"] is None


def test_plain_message_keeps_what_is_not_only_text() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    mixed = {"role": "user", "content": [{"type": "text", "text": "what?"}, image]}
    assert plain_message(mixed) is mixed
    text = {"role": "user", "content": "hello"}
    assert plain_message(text) is text


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"messages": []},
        {"messages": "hi"},
        {"messages": ["hi"]},
        {"messages": [{"content": "no role"}]},
        {"model": 4, "messages": [{"role": "user", "content": "x"}]},
    ],
)
def test_malformed_requests_are_refused(body: Any) -> None:
    with pytest.raises(BadRequest):
        chat_arguments(body, Settings())


# -- errors -------------------------------------------------------------------------


def test_bad_requests_get_an_openai_style_error(serve) -> None:
    client = serve(lemonade())
    # One connection for all of them: each answer must leave it usable.
    editor = http.client.HTTPConnection(client.base_url.host, client.base_url.port)

    def send(method: str, path: str, body: bytes | None = None) -> tuple[int, Any]:
        editor.request(method, path, body)
        response = editor.getresponse()
        return response.status, json.loads(response.read())

    status, answer = send("POST", "/v1/chat/completions", b"{nope")
    assert status == 400 and answer["error"]["type"] == "invalid_request_error"
    status, answer = send("POST", "/v1/chat/completions", b'{"model": "m"}')
    assert status == 400 and "messages" in answer["error"]["message"]
    status, answer = send("POST", "/v1/embeddings", b'{"input": "x"}')
    assert status == 404 and answer["error"]["type"] == "not_found"
    status, answer = send("GET", "/v1/nothing")
    assert status == 404 and answer["error"]["type"] == "not_found"
    status, answer = send("GET", "/v1/models")
    assert status == 200 and answer["data"]
    editor.close()


def test_a_body_of_unknown_length_closes_the_connection(serve) -> None:
    client = serve(lemonade())
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b'1d\r\n{"messages": [{"role": "u"}]}\r\n0\r\n\r\n'
        )
        editor.settimeout(5)
        received = b""
        while chunk := editor.recv(4096):  # until the server closes
            received += chunk
    # One answer, and the unread body is not taken for a second request.
    assert received.count(b"HTTP/1.1") == 1
    assert received.startswith(b"HTTP/1.1 400") and b"Content-Length" in received


def test_lemonade_errors_are_passed_on(serve) -> None:
    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model nope not found"}})

    for stream in (False, True):
        response = ask(serve(lemonade(missing)), stream=stream)
        assert response.status_code == 502
        error = response.json()["error"]
        assert error["type"] == "upstream_error"
        assert "HTTP 404" in error["message"] and "nope not found" in error["message"]

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert serve(unreachable).get("/models").status_code == 502


def test_a_bug_is_reported_and_not_left_hanging(serve) -> None:
    def crash(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("unexpected")

    log: list[str] = []
    client = serve(lemonade(crash), log)
    for stream in (False, True):
        response = ask(client, stream=stream)
        assert response.status_code == 500
        assert response.json()["error"] == {
            "message": "RuntimeError: unexpected",
            "type": "server_error",
        }
    assert log.count("  RuntimeError: unexpected") == 2
    assert client.get("/models").status_code == 200


def test_control_characters_stay_out_of_the_log(serve) -> None:
    log: list[str] = []
    client = serve(lemonade(), log)
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    with socket.create_connection((host, port)) as editor:
        editor.sendall(b"GET /v1/nope\x1b[31m HTTP/1.1\r\nHost: x\r\n\r\n")
        assert editor.recv(4096).startswith(b"HTTP/1.1 404")
    (line,) = log
    assert "/v1/nope?[31m" in line and "\x1b" not in line


def test_an_error_after_the_stream_started_ends_it(serve) -> None:
    broken = sse(
        delta(content="The answer is"),
        {"error": {"message": "backend crashed", "type": "backend_error"}},
    )
    chunks = events(ask(serve(lemonade(broken)), stream=True))
    assert "".join(deltas(chunks[:-1], "content")) == "The answer is"
    assert chunks[-1] == {
        "error": {
            "message": "Lemonade error: backend crashed",
            "type": "upstream_error",
        }
    }


def test_a_bug_after_the_stream_started_ends_it(serve) -> None:
    def breaks(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            yield sse(delta(content="The answer is"))
            raise RuntimeError("boom")

        return httpx.Response(200, content=body())

    chunks = events(ask(serve(lemonade(breaks)), stream=True))
    assert "".join(deltas(chunks[:-1], "content")) == "The answer is"
    assert chunks[-1] == {
        "error": {"message": "RuntimeError: boom", "type": "server_error"}
    }


def test_stopping_the_reply_stops_lemonade(serve) -> None:
    sent = {"chunks": 0}

    def endless(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            # A long tool call: hidden text, so nothing is written to the editor.
            yield sse(delta(content="<tool_call>"))
            while sent["chunks"] < 2000:
                sent["chunks"] += 1
                time.sleep(0.005)
                yield sse(delta(content=f"{sent['chunks']} "))

        return httpx.Response(200, content=body())

    log: list[str] = []
    client = serve(lemonade(endless), log)
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    request = json.dumps(
        {"stream": True, "messages": [{"role": "user", "content": "go"}]}
    ).encode()
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        while sent["chunks"] < 5:
            time.sleep(0.005)
    # The editor has hung up, as it does when the user presses stop.

    deadline = time.monotonic() + 5
    while not log and time.monotonic() < deadline:
        time.sleep(0.01)
    assert log == ["  the client stopped the reply"]
    stopped_at = sent["chunks"]
    time.sleep(0.1)
    assert sent["chunks"] == stopped_at < 2000


# -- the command --------------------------------------------------------------------


def test_serve_command(monkeypatch: pytest.MonkeyPatch) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    settings = Settings(base_url="http://lemonade.test/v1")
    transport = httpx.MockTransport(lemonade())
    served: list[str] = []

    def until_ctrl_c(server: ProxyServer) -> None:
        served.append(server.url)
        raise KeyboardInterrupt

    monkeypatch.setattr(ProxyServer, "serve_forever", until_ctrl_c)
    assert cli.serve(settings, ui, "127.0.0.1", 0, transport) == 0
    assert isinstance(ui.out, io.StringIO)
    shown = ui.out.getvalue()
    assert f"Chat Completions URL: {served[0]}/chat/completions" in shown
    assert "serving Lemonade at http://lemonade.test/v1" in shown

    # A port that is taken, and a Lemonade that is down.
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert cli.serve(settings, ui, "127.0.0.1", port, transport) == 1
    assert f"Cannot listen on 127.0.0.1:{port}" in ui.out.getvalue()

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert cli.serve(settings, ui, transport=httpx.MockTransport(down)) == 1
    assert "Could not reach Lemonade Server" in ui.out.getvalue()


def test_main_runs_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, int]] = []
    monkeypatch.setattr(
        cli,
        "serve",
        lambda settings, ui, host, port: (
            calls.append((settings.model, host, port)) or 0
        ),
    )
    assert cli.main(["serve"]) == 0
    assert cli.main(["serve", "--port", "8080", "--host", "0.0.0.0", "-m", "x"]) == 0
    assert calls[0][1:] == ("127.0.0.1", 13315)
    assert calls[1] == ("x", "0.0.0.0", 8080)
