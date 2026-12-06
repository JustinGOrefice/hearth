"""Tests for the Lemonade client, using streams shaped like real NPU output."""

import json

import httpx
import pytest

from hearth.llm import (
    REPETITION,
    LemonadeClient,
    LemonadeError,
    ThinkingFilter,
    ToolCallTextFilter,
    drop_repeated_token,
    flatten_tool_history,
    loop_start,
    parse_arguments,
    parse_harmony,
    parse_text_tool_calls,
    split_thinking,
    strip_leaked_turns,
    strip_tool_call_text,
    thinks_first,
)


def sse(*chunks: dict | str) -> bytes:
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode()


def delta(finish_reason=None, **fields) -> dict:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


# Recorded from Lemonade 2026.49 with Qwen3-4B-Instruct-2507-NPU: the raw tag
# text streams as content, "finish_reason: stop" comes before the structured
# tool_calls delta, and the call id is "-".
NPU_TOOL_STREAM = sse(
    delta(content="<tool_call>"),
    delta(content='\n{"name":'),
    delta(content=' "bash",'),
    delta(content=' "arguments": {"command'),
    delta(content='": "ls /'),
    delta(content='tmp"}}\n</tool_call>'),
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


def make_client(handler) -> LemonadeClient:
    return LemonadeClient(
        "http://lemonade.test/v1", transport=httpx.MockTransport(handler)
    )


def stream_response(body: bytes):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    return handler


def test_npu_tool_call_stream_is_parsed_and_tags_hidden() -> None:
    shown: list[str] = []
    client = make_client(stream_response(NPU_TOOL_STREAM))

    result = client.chat(
        [{"role": "user", "content": "hi"}], model="m", on_text=shown.append
    )

    assert shown == []  # nothing but the hidden tool call
    assert result.content == ""
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "bash"
    assert call.arguments == {"command": "ls /tmp"}
    assert call.id.startswith("call_")
    assert result.finish_reason == "stop"
    assert result.usage["prompt_tokens"] == 154


def test_text_reply_streams_and_reasoning_is_separate() -> None:
    body = sse(
        delta(reasoning_content="thinking..."),
        delta(content="Hello! How"),
        delta(content=" are you?", finish_reason="stop"),
        "[DONE]",
    )
    shown: list[str] = []
    thoughts: list[str] = []
    client = make_client(stream_response(body))

    result = client.chat(
        [], model="m", on_text=shown.append, on_reasoning=thoughts.append
    )

    assert "".join(shown) == "Hello! How are you?"
    assert result.content == "Hello! How are you?"
    assert result.reasoning == "thinking..."
    assert result.tool_calls == []


def test_text_only_tool_call_falls_back_to_parsing() -> None:
    body = sse(
        delta(content="Let me look.\n<tool_call>"),
        delta(content='{"name": "read_file", "arguments": {"path": "a.txt"}}'),
        delta(content="</tool_call>"),
        "[DONE]",
    )
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append
    )

    assert "".join(shown) == "Let me look.\n"
    assert result.content == "Let me look."
    assert [(c.name, c.arguments) for c in result.tool_calls] == [
        ("read_file", {"path": "a.txt"})
    ]


def test_streamed_argument_fragments_are_joined_and_ids_made_unique() -> None:
    body = sse(
        delta(
            tool_calls=[
                {"index": 0, "id": "x", "function": {"name": "glob", "arguments": ""}}
            ]
        ),
        delta(tool_calls=[{"index": 0, "function": {"arguments": '{"pattern":'}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": ' "*.py"}'}}]),
        delta(
            tool_calls=[
                {"index": 1, "id": "x", "function": {"name": "grep", "arguments": "{"}}
            ]
        ),
        "[DONE]",
    )
    result = make_client(stream_response(body)).chat([], model="m")

    first, second = result.tool_calls
    assert first.id == "x"
    assert first.arguments == {"pattern": "*.py"}
    assert second.id != "x"
    assert second.parse_error is not None


def test_request_body_includes_tools_and_stream() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse(delta(content="ok"), "[DONE]"))

    tools = [{"type": "function", "function": {"name": "t"}}]
    make_client(handler).chat(
        [{"role": "user", "content": "x"}], model="M", tools=tools, max_tokens=7
    )

    assert seen["model"] == "M"
    assert seen["stream"] is True
    assert seen["tools"] == tools
    assert seen["max_tokens"] == 7


def test_http_error_message_is_surfaced() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": {"message": "Model 'nope' was not found."}}
        )

    with pytest.raises(LemonadeError, match="HTTP 404: Model 'nope' was not found"):
        make_client(handler).chat([], model="nope")


def test_error_event_mid_stream_raises() -> None:
    body = sse(delta(content="par"), {"error": {"message": "backend crashed"}})
    with pytest.raises(LemonadeError, match="backend crashed"):
        make_client(stream_response(body)).chat([], model="m")


def test_connection_failure_raises_lemonade_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = make_client(handler)
    with pytest.raises(LemonadeError, match="Cannot reach Lemonade"):
        client.health()
    with pytest.raises(LemonadeError, match="Lost connection"):
        client.chat([], model="m")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>some other web app</html>"),
        httpx.Response(200, json=["not", "an", "object"]),
    ],
)
def test_non_lemonade_answer_raises_lemonade_error(response: httpx.Response) -> None:
    client = make_client(lambda request: response)
    with pytest.raises(LemonadeError):
        client.health()


def test_server_info_endpoints() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "version": "1"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "a"}, "junk"]})
        if request.url.path == "/v1/models/a":
            return httpx.Response(200, json={"id": "a", "context_length": 4096})
        return httpx.Response(500, text="boom")

    with make_client(handler) as client:
        assert client.health()["version"] == "1"
        assert client.list_models() == [{"id": "a"}]
        assert client.model_info("a")["context_length"] == 4096
        with pytest.raises(LemonadeError, match="HTTP 500: boom"):
            client.model_info("b")


@pytest.mark.parametrize(
    ("raw", "expected", "has_error"),
    [
        (None, {}, False),
        ("", {}, False),
        ({"a": 1}, {"a": 1}, False),
        ('{"a": 1}', {"a": 1}, False),
        ('```json\n{"a": 1}\n```', {"a": 1}, False),
        ("[1, 2]", {}, True),
        ("{not json", {}, True),
    ],
)
def test_parse_arguments(raw, expected, has_error) -> None:
    arguments, error = parse_arguments(raw)
    assert arguments == expected
    assert (error is not None) == has_error


def test_parse_text_tool_calls_skips_garbage() -> None:
    text = (
        "<tool_call>not json</tool_call>"
        '<tool_call>{"no_name": 1}</tool_call>'
        "<tool_call></tool_call>"
        '<tool_call>{"name": "x", "parameters": {"k": "v"}}</tool_call>'
    )
    calls = parse_text_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [("x", {"k": "v"})]


def test_parse_text_tool_calls_accepts_other_name_keys() -> None:
    # Recorded from Qwen3-4B-Instruct-2507-NPU, which wrote "function".
    text = (
        '<tool_call>\n{"function": "todo_write", "arguments": {"todos": []}}\n'
        "</tool_call></tool_call>"
        '<tool_call>{"tool": "glob", "arguments": {"pattern": "*"}}</tool_call>'
        '<tool_call>{"type": "function", "function": {"name": "bash", '
        '"arguments": "{\\"command\\": \\"ls\\"}"}}</tool_call>'
    )
    calls = parse_text_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [
        ("todo_write", {"todos": []}),
        ("glob", {"pattern": "*"}),
        ("bash", {"command": "ls"}),
    ]


def test_broken_json_call_with_a_name_is_reported_not_dropped() -> None:
    text = '<tool_call>{"name": "write_file", "arguments": {"path" "x"}}</tool_call>'
    (call,) = parse_text_tool_calls(text)
    assert call.name == "write_file" and call.arguments == {}
    assert call.parse_error and "not valid JSON" in call.parse_error
    assert call.raw_arguments.startswith('{"name": "write_file"')


def test_strip_tool_call_text() -> None:
    text = 'Before <tool_call>{"name": "x"}</tool_call></tool_call> after'
    assert strip_tool_call_text(text) == "Before  after"


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 11, 1000])
def test_text_filter_handles_any_chunking(size: int) -> None:
    text = (
        'Plain <b>html</b> stays. <tool_call>{"name": "x"}</tool_call>'
        "</tool_call>Then more text <tool"
    )
    text_filter = ToolCallTextFilter()
    out = "".join(
        text_filter.feed(text[i : i + size]) for i in range(0, len(text), size)
    )
    out += text_filter.flush()
    assert out == "Plain <b>html</b> stays. Then more text <tool"


def test_text_filter_drops_unclosed_call_on_flush() -> None:
    text_filter = ToolCallTextFilter()
    assert text_filter.feed("hi <tool_call>{") == "hi "
    assert text_filter.flush() == ""


@pytest.mark.parametrize(
    ("before", "final_chunk", "expected"),
    [
        # Recorded endings from the NPU backend, against streaming-off output.
        ('print("hi', '")")', '")'),
        ("1, 2, 3,", " 4, 5..", " 4, 5."),
        ('pip."}}\n</tool_call>', "</tool_call>", ""),
        ("Hello there", "! 😊", "! 😊"),  # nothing repeated, nothing removed
        ("Wow", "!!!!", "!!"),
        # Qwen gives each digit its own token: recorded "100" arrived as "1000".
        ("", "1000", "100"),
        ("The total is ", "10000", "1000"),  # one repeated 0, not "00"
        ("", "", ""),
    ],
)
def test_drop_repeated_token(before: str, final_chunk: str, expected: str) -> None:
    assert drop_repeated_token(before, final_chunk) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Both from Qwen3.5-4B-NPU benchmark runs.
        ("Now I'll rename it using edit_file.\nuser\n\nuser\nuser\nuser",
         "Now I'll rename it using edit_file."),
        ("Let me look at the files.\n</think>\n\n\nuser\nwork\nassistant",
         "Let me look at the files.\n</think>"),
        # A role word in a real reply stays.
        ("Pick one:\nuser\nadmin", "Pick one:\nuser\nadmin"),
        ("Roles:\nuser\nThe user role can read every file in the project.",
         "Roles:\nuser\nThe user role can read every file in the project."),
    ],
)  # fmt: skip
def test_strip_leaked_turns(text: str, expected: str) -> None:
    assert strip_leaked_turns(text) == expected


def test_loop_start_finds_where_a_loop_begins() -> None:
    lead = "Now I need to update api.py and jobs.py."
    looping = lead + "\nuser\n" * 150  # as Qwen3.5-4B-NPU did
    start = loop_start(looping)
    assert start is not None and looping[:start] == lead + "\nuser\n"
    assert loop_start("=" * 700) == 1
    assert loop_start("ab" * 250) is None  # too short to call it a loop
    prose = " ".join(f"line {n} says something different" for n in range(100))
    assert loop_start(prose) is None


def test_looping_stream_is_cut_off_and_closed() -> None:
    sent: list[int] = []

    def chunks():
        yield delta(content="Now I need to update the two files.")
        for n in range(10_000):  # far more than any reply; the client must stop
            sent.append(n)
            yield delta(content="\nuser\n")

    def handler(request: httpx.Request) -> httpx.Response:
        body = (sse(chunk) for chunk in chunks())
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    reply = make_client(handler).chat([], model="m")

    assert reply.finish_reason == REPETITION
    # The loop is cut after its first "\nuser", and that leaked turn goes too.
    assert reply.content == "Now I need to update the two files."
    assert len(sent) < 300


def test_final_chunk_repair_is_opt_in() -> None:
    body = sse(
        delta(content="1, 2, 3,"), delta(content=" 4, 5..", finish_reason="stop")
    )
    shown: list[str] = []
    repaired = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append, repair_final_chunk=True
    )
    assert repaired.content == "1, 2, 3, 4, 5."
    assert "".join(shown) == "1, 2, 3, 4, 5."
    plain = make_client(stream_response(body)).chat([], model="m")
    assert plain.content == "1, 2, 3, 4, 5.."


def test_debug_log_records_request_and_stream(tmp_path) -> None:
    log = tmp_path / "debug.log"
    client = LemonadeClient(
        "http://lemonade.test/v1",
        transport=httpx.MockTransport(
            stream_response(sse(delta(content="hi"), "[DONE]"))
        ),
        debug_log=log,
    )
    client.chat([{"role": "user", "content": "yo"}], model="m")
    text = log.read_text()
    assert ">>> REQUEST" in text and '"content": "yo"' in text
    assert "<<< RESPONSE" in text and "data: [DONE]" in text


# -- Qwen3.5: XML-style tool calls and thinking streamed as content -----------------


def test_parses_xml_style_tool_calls() -> None:
    text = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n"
        "<parameter=offset>\n20\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=edit_file>\n<parameter=old_text>\nx = 1\ny = 2\n"
        "</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    first, second = parse_text_tool_calls(text)
    assert (first.name, first.arguments) == (
        "read_file",
        {"path": "src/a.py", "offset": 20},
    )
    assert second.arguments == {"old_text": "x = 1\ny = 2", "replace_all": True}
    assert strip_tool_call_text("Checking." + text) == "Checking."


def test_parses_an_xml_call_cut_off_at_the_end_of_the_stream() -> None:
    (call,) = parse_text_tool_calls(
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n**/*.py"
    )
    assert (call.name, call.arguments) == ("glob", {"pattern": "**/*.py"})


def test_split_thinking() -> None:
    assert split_thinking("plan it\n</think>\n\nanswer") == ("plan it", "\n\nanswer")
    assert split_thinking("<think>a</think>b") == ("a", "b")
    assert split_thinking("no thinking here") == ("", "no thinking here")


def test_streamed_thinking_then_xml_call_becomes_a_tool_call() -> None:
    # The shape Qwen3.5-4B-NPU streams through Lemonade.
    body = sse(
        delta(content="I should use glob to find the files.\n</think>\n\n"),
        delta(content="<tool_call>\n<function=glob>\n<parameter=pattern>\n"),
        delta(content="tests/test_*.py\n</parameter>\n</function>\n</tool_call>\n",
              finish_reason="stop"),
    )  # fmt: skip
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append
    )
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("glob", {"pattern": "tests/test_*.py"})
    assert result.content == ""
    assert result.reasoning == "I should use glob to find the files."
    assert "<function=" not in "".join(shown)


def test_thinking_filter_splits_at_a_tag_cut_across_chunks() -> None:
    thinking_filter = ThinkingFilter(opened=True)
    pieces = [
        thinking_filter.feed(p) for p in ("plan <b", "> it\n</thi", "nk>\n\nDone", ".")
    ]
    assert "".join(thinking for thinking, _ in pieces) == "plan <b> it\n"
    assert "".join(answer for _, answer in pieces) == "\n\nDone."
    assert thinking_filter.flush() == ("", "")

    unfinished = ThinkingFilter(opened=True)
    assert unfinished.feed("still thinking </th") == ("still thinking ", "")
    assert unfinished.flush() == ("</th", "")


def test_thinking_filter_finds_a_think_tag_at_the_start() -> None:
    tagged = ThinkingFilter()
    pieces = [tagged.feed(p) for p in ("\n<thi", "nk>plan", " it</think>Done")]
    assert pieces == [("", ""), ("plan", ""), (" it", "Done")]

    # Anything else at the start is the answer, and so is a tag further on.
    plain = ThinkingFilter()
    assert plain.feed("<") == ("", "")
    assert plain.feed("b>Bold</b> and <think>") == ("", "<b>Bold</b> and <think>")
    assert plain.feed("</think>") == ("", "</think>")

    cut_short = ThinkingFilter()
    assert cut_short.feed("<thi") == ("", "")
    assert cut_short.flush() == ("", "<thi")


def test_a_think_tag_streams_apart_from_the_answer_on_any_model() -> None:
    body = sse(delta(content="<think>Greet"), delta(content=" them.</think>Hello!"))
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append, on_reasoning=thoughts.append
    )
    assert ("".join(thoughts), "".join(shown)) == ("Greet them.", "Hello!")
    assert (result.reasoning, result.content) == ("Greet them.", "Hello!")


def test_a_think_tag_after_the_thinking_is_left_alone() -> None:
    assert split_thinking("a</think>b</think>c") == ("a", "b</think>c")
    # Editing this very file: the tag is in the call's arguments.
    body = sse(
        delta(
            content="Fix the constant.\n</think>\n\n<tool_call>\n<function=edit_file>"
        ),
        delta(content="\n<parameter=old_text>\nCLOSE = '</think>'\n</parameter>\n"),
        delta(content="</function>\n</tool_call>", finish_reason="stop"),
    )
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_reasoning=thoughts.append
    )
    (call,) = result.tool_calls
    assert call.arguments == {"old_text": "CLOSE = '</think>'"}
    assert result.reasoning == "".join(thoughts).strip() == "Fix the constant."


def test_only_qwen35_on_the_npu_opens_with_thinking() -> None:
    assert thinks_first("Qwen3.5-4B-NPU")
    assert not thinks_first("Qwen3.5-4B-GGUF")  # llama.cpp separates it itself
    assert not thinks_first("Qwen3-4B-Instruct-2507-NPU")


def test_qwen35_thinking_streams_apart_from_the_answer() -> None:
    body = sse(
        delta(content="The port is in config.toml"),
        delta(content=".\n</th"),
        delta(content="ink>\n\nIt listens"),
        delta(content=" on 8417.", finish_reason="stop"),
    )
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, on_reasoning=thoughts.append
    )
    assert "".join(thoughts) == "The port is in config.toml.\n"
    assert "".join(shown) == "\n\nIt listens on 8417."
    assert result.content == "It listens on 8417."
    assert result.reasoning == "The port is in config.toml."


def test_thinking_that_never_closes_is_the_reply() -> None:
    # Qwen3.5-4B-NPU sometimes derails before it writes </think>.
    body = sse(
        delta(content="Now I'll rename it using edit_file."),
        delta(content="\nuser\n\nuser\nuser", finish_reason="stop"),
    )
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, on_reasoning=thoughts.append
    )
    # It streamed once, as thinking, and the agent gets it as the reply.
    assert "".join(thoughts).startswith("Now I'll rename it using edit_file.")
    assert shown == []
    assert result.content == "Now I'll rename it using edit_file."
    assert result.reasoning == ""


@pytest.mark.parametrize(
    ("first", "options"),
    [
        # The server took the thinking out itself.
        (delta(reasoning_content="Greet them."), None),
        # Thinking was turned off for the request.
        (delta(), {"enable_thinking": False}),
    ],
)
def test_qwen35_reply_without_thinking_streams_as_the_answer(
    first: dict, options: dict | None
) -> None:
    body = sse(first, delta(content="Hello"), delta(content=" there."))
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, options=options
    )
    assert shown == ["Hello", " there."]
    assert result.content == "Hello there."


def test_options_join_the_request_without_replacing_its_own_fields() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse(delta(content="ok"), "[DONE]"))

    make_client(handler).chat(
        [], model="m", options={"top_p": 0.9, "stop": ["\n"], "stream": False}
    )
    assert (seen["top_p"], seen["stop"], seen["stream"]) == (0.9, ["\n"], True)


def test_on_event_sees_each_chunk_and_can_stop_the_reply() -> None:
    body = sse(delta(content="one"), delta(content="two"), delta(content="three"))
    seen: list[int] = []
    make_client(stream_response(body)).chat(
        [], model="m", on_event=lambda: seen.append(1)
    )
    assert len(seen) == 3

    shown: list[str] = []

    def stop_at_two() -> None:
        if shown:
            raise ConnectionError("the reader left")

    with pytest.raises(ConnectionError):
        make_client(stream_response(body)).chat(
            [], model="m", on_text=shown.append, on_event=stop_at_two
        )
    assert shown == ["one"]


# -- gpt-oss: OpenAI's Harmony format as plain text ---------------------------------


def test_harmony_tool_call_as_gpt_oss_wrote_it() -> None:
    text = (
        "<|channel|>analysis<|message|>We need to inspect config file. Let's list "
        "files.<|end|><|start|>assistant<|channel|>commentary to=functions.glob "
        '<|constrain|>json<|message|>{"path":"", "pattern":"*"}'
    )
    thinking, answer, (call,) = parse_harmony(text)
    assert thinking == "We need to inspect config file. Let's list files."
    assert answer == ""
    assert (call.name, call.arguments) == ("glob", {"path": "", "pattern": "*"})


def test_harmony_recipient_before_channel_and_call_end() -> None:
    text = (
        "<|start|>assistant to=functions.read_file<|channel|>commentary json"
        '<|message|>{"path": "a.py"}<|call|>'
    )
    _, _, (call,) = parse_harmony(text)
    assert (call.name, call.arguments) == ("read_file", {"path": "a.py"})


def test_harmony_final_answer() -> None:
    text = (
        "<|channel|>analysis<|message|>The config says 8417.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The server listens on 8417."
    )
    assert parse_harmony(text) == (
        "The config says 8417.",
        "The server listens on 8417.",
        [],
    )


def test_streamed_harmony_becomes_a_tool_call() -> None:
    body = sse(
        delta(content="<|channel|>analysis<|message|>List files.<|end|>"),
        delta(content="<|start|>assistant<|channel|>commentary to=functions.glob "),
        delta(content='<|constrain|>json<|message|>{"pattern": "*.toml"}<|call|>',
              finish_reason="stop"),
    )  # fmt: skip
    result = make_client(stream_response(body)).chat([], model="gpt-oss-20b-NPU")
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("glob", {"pattern": "*.toml"})
    assert (result.content, result.reasoning) == ("", "List files.")


def test_streamed_harmony_shows_only_the_final_answer() -> None:
    body = sse(
        delta(content="<|channel|>analysis<|message|>Think<|end|><|sta"),
        delta(content="rt|>assistant<|channel|>final<|mess"),
        delta(content="age|>The port "),
        delta(content="is 8417.", finish_reason="stop"),
    )
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="gpt-oss-20b-NPU", on_text=shown.append
    )
    assert "".join(shown) == "The port is 8417."
    assert result.content == "The port is 8417."


def test_unload_posts_to_unload_and_reports_errors() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"status": "success"})

    make_client(handler).unload()
    assert seen == ["POST /v1/unload"]
    with pytest.raises(LemonadeError, match="HTTP 500"):
        make_client(lambda r: httpx.Response(500, text="no")).unload()


def test_flatten_tool_history_for_harmony_models() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "glob", "arguments": '{"pattern": "*"}'}},
                {"id": "b", "type": "function",
                 "function": {"name": "read_file", "arguments": {"path": "x"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "x"},
        {"role": "tool", "tool_call_id": "b", "content": "hello"},
        {"role": "assistant", "content": "Done."},
    ]  # fmt: skip
    assert flatten_tool_history(messages) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        # The tool-call message is dropped: the template would render it as a
        # final answer, and gpt-oss would then start the task over.
        {"role": "user", "content": '[You called glob({"pattern": "*"}). Result:]\nx'},
        {
            "role": "user",
            "content": '[You called read_file({"path": "x"}). Result:]\nhello',
        },
        {"role": "assistant", "content": "Done."},
    ]


def test_flatten_keeps_text_said_alongside_a_tool_call() -> None:
    flat = flatten_tool_history(
        [{"role": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "a", "function": {"name": "glob", "arguments": "{}"}}]}]
    )  # fmt: skip
    assert flat == [{"role": "assistant", "content": "Checking."}]


def test_gpt_oss_requests_are_flattened_and_others_are_not() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return stream_response(sse(delta(content="ok", finish_reason="stop")))(request)

    history = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "glob", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "x"},
    ]  # fmt: skip
    make_client(handler).chat(history, model="gpt-oss-20b-NPU")
    make_client(handler).chat(history, model="Qwen3-4B-Instruct-2507-NPU")
    assert sent[0]["messages"] == [
        {"role": "user", "content": "[You called glob({}). Result:]\nx"}
    ]
    assert sent[1]["messages"] == history


def test_harmony_reply_with_a_stray_role_prefix() -> None:
    body = sse(
        delta(content="assistant<|channel|>analysis<|message|>Check.<|end|>"),
        delta(content="<|start|>assistant<|channel|>final<|message|>8417",
              finish_reason="stop"),
    )  # fmt: skip
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="gpt-oss-20b-NPU", on_text=shown.append
    )
    assert result.content == "8417" and "".join(shown) == "8417"
