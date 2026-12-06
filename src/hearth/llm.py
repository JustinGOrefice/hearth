"""Client for Lemonade Server's OpenAI-compatible Chat Completions API.

Lemonade's NPU backend (`ryzenai-llm`) has a few streaming habits this module
smooths over:

* It streams the model's raw ``<tool_call>{...}</tool_call>`` text as ordinary
  content, then sends the parsed ``tool_calls`` delta at the very end.
* That final delta arrives *after* a chunk with ``finish_reason: "stop"``, so
  the stream must be read until ``[DONE]``.
* Every call gets the id ``"-"``, so ids are reassigned to be unique.
* Some models only ever write the text form; it is parsed as a fallback.
  Most write JSON inside ``<tool_call>``; Qwen3.5 writes XML-style
  ``<function=name><parameter=key>value</parameter></function>``.
* Reasoning models such as Qwen3.5 stream their thinking as ordinary content
  ending in ``</think>``; that part is moved to ``reasoning``, and goes to
  ``on_reasoning`` as it streams (see ``ThinkingFilter``). Thinking that never
  reaches ``</think>`` is the whole reply: it streams as thinking, and is the
  ``content`` of the result.
* gpt-oss writes OpenAI's Harmony format as plain text: ``<|channel|>analysis``
  for thinking, ``<|channel|>commentary to=functions.NAME ... <|message|>{json}``
  for a tool call and ``<|channel|>final`` for the answer. The NPU server also
  drops ``tool_calls`` from earlier assistant messages, which gpt-oss's chat
  template then rejects, so its history is sent flattened (see
  ``flatten_tool_history``).
* The chunk carrying ``finish_reason`` repeats the last token (``5..`` for
  ``5.``), which streaming-off output does not. ``repair_final_chunk`` drops
  the repeat.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

TextCallback = Callable[[str], None]
EventCallback = Callable[[], None]

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_XML_PARAMETER = re.compile(
    r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL
)
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
HARMONY_MESSAGE = "<|message|>"
# One Harmony message: a header (channel, recipient), then its body, which ends
# at <|end|>, <|call|>, <|return|>, the next message or the end of the text.
_HARMONY = re.compile(
    r"((?:<\|start\|>[^<]*)?(?:<\|channel\|>|to=)[^<]*"
    r"(?:<\|(?:channel|constrain)\|>[^<]*)*)"
    r"<\|message\|>(.*?)(?=<\|end\|>|<\|call\|>|<\|return\|>|<\|start\|>|<\|channel\|>|$)",
    re.DOTALL,
)
_HARMONY_CHANNEL = re.compile(r"<\|channel\|>\s*(\w+)")
_HARMONY_RECIPIENT = re.compile(r"\bto=(?:functions\.)?([\w.-]+)")


class LemonadeError(RuntimeError):
    """Lemonade could not be reached or answered with an error."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None

    def to_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments or json.dumps(self.arguments),
            },
        }


@dataclass
class Completion:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def parse_arguments(
    raw: str | dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Decode a tool call's arguments; returns (arguments, error message)."""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON ({exc.msg})"
    if not isinstance(value, dict):
        return {}, "arguments must be a JSON object"
    return value, None


def parse_text_tool_calls(content: str) -> list[ToolCall]:
    """Find tool calls the model wrote as text inside ``<tool_call>`` tags.

    The body is JSON (``{"name": ..., "arguments": {...}}``) for most models,
    or XML-style ``<function=name><parameter=key>value</parameter></function>``.
    """
    calls: list[ToolCall] = []
    for match in _TOOL_CALL_BLOCK.finditer(content):
        body = match.group(1).strip()
        if not body:
            continue
        if body.startswith("<function="):
            calls.extend(_parse_xml_calls(body))
            continue
        if call := _parse_json_call(body):
            calls.append(call)
    return calls


# Keys models use for the tool's name: Qwen3-4B sometimes writes "function".
_NAME_KEYS = ("name", "function", "tool", "tool_name")
_NAME_IN_TEXT = re.compile(r'"(?:name|function|tool|tool_name)"\s*:\s*"([\w.-]+)"')


def _parse_json_call(body: str) -> ToolCall | None:
    """One JSON tool call; None when no tool name can be found in it."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        # Broken JSON with a readable name: tell the model to try again.
        if match := _NAME_IN_TEXT.search(body):
            return ToolCall(
                id=new_call_id(),
                name=match.group(1),
                arguments={},
                raw_arguments=body,
                parse_error=f"the tool call is not valid JSON ({exc.msg})",
            )
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("function"), dict):  # OpenAI's nested shape
        data = data["function"]
    name = next((data[k] for k in _NAME_KEYS if isinstance(data.get(k), str)), None)
    if not name:
        return None
    raw = data.get("arguments", data.get("parameters", {}))
    arguments, error = parse_arguments(raw)
    return ToolCall(
        id=new_call_id(),
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments),
        parse_error=error,
    )


def _parse_xml_calls(body: str) -> list[ToolCall]:
    calls = []
    for function in _XML_FUNCTION.finditer(body):
        arguments = {
            key: _xml_value(value)
            for key, value in _XML_PARAMETER.findall(function.group(2))
        }
        calls.append(
            ToolCall(
                id=new_call_id(),
                name=function.group(1),
                arguments=arguments,
                raw_arguments=json.dumps(arguments),
            )
        )
    return calls


def _xml_value(text: str) -> Any:
    """A parameter's value: JSON when it parses as a number, list and so on."""
    value = text.removeprefix("\n").removesuffix("\n")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return value
    return value if isinstance(decoded, str) else decoded


def parse_harmony(text: str) -> tuple[str, str, list[ToolCall]]:
    """Split a Harmony-format reply into (thinking, answer, tool calls)."""
    thinking: list[str] = []
    answer: list[str] = []
    calls: list[ToolCall] = []
    for header, body in _HARMONY.findall(text):
        channel_match = _HARMONY_CHANNEL.search(header)
        channel = channel_match.group(1) if channel_match else ""
        recipient = _HARMONY_RECIPIENT.search(header)
        if recipient:
            arguments, error = parse_arguments(body.strip())
            calls.append(
                ToolCall(
                    id=new_call_id(),
                    name=recipient.group(1),
                    arguments=arguments,
                    raw_arguments=body.strip() or "{}",
                    parse_error=error,
                )
            )
        elif channel == "final":
            answer.append(body.strip())
        else:  # analysis, or commentary meant for the user
            thinking.append(body.strip())
    return "\n".join(t for t in thinking if t), "\n".join(answer), calls


def is_harmony_model(model: str) -> bool:
    return model.lower().startswith("gpt-oss")


def thinks_first(model: str) -> bool:
    """True for models whose replies open with thinking and no ``<think>`` tag.

    Seen from Qwen3.5 on the NPU backend, which leaves the thinking in the
    content.
    """
    name = model.lower()
    return name.startswith("qwen3.5") and name.endswith("-npu")


def flatten_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rewrite tool calls and results as plain messages, for Harmony models.

    Each tool result becomes a user message that names the call it answers.
    The assistant's tool-call messages are dropped (keeping any text in them):
    the chat template would render them as final answers, and then gpt-oss
    takes every result for a new request and starts the task over.
    """
    calls: dict[str, str] = {}
    flat: list[dict[str, Any]] = []
    for message in messages:
        tool_calls = message.get("tool_calls") or []
        if message["role"] == "assistant" and tool_calls:
            for call in tool_calls:
                function = call.get("function") or {}
                arguments = function.get("arguments") or "{}"
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                calls[str(call.get("id"))] = f"{function.get('name')}({arguments})"
            if message.get("content"):
                flat.append({"role": "assistant", "content": message["content"]})
        elif message["role"] == "tool":
            call_text = calls.get(str(message.get("tool_call_id")), "a tool")
            flat.append(
                {
                    "role": "user",
                    "content": f"[You called {call_text}. Result:]\n"
                    f"{message['content']}",
                }
            )
        else:
            flat.append(message)
    return flat


def split_thinking(text: str) -> tuple[str, str]:
    """Split ``thinking</think>answer`` into (thinking, answer).

    The first ``</think>`` ends the thinking, so that one further on, in the
    answer or in a tool call's arguments, stays where it is.
    """
    if THINK_CLOSE not in text:
        return "", text
    thinking, _, answer = text.partition(THINK_CLOSE)
    return thinking.replace("<think>", "").strip(), answer


_ROLE_LINE = re.compile(r"^[ \t]*(user|assistant|system)[ \t]*$", re.MULTILINE)


def strip_leaked_turns(text: str) -> str:
    """Drop the start of a made-up next turn from the end of a reply.

    A small model sometimes ends its turn and goes on to write the next one,
    which arrives as a bare role name on its own line and then short lines
    ("...using edit_file.\nuser\n\nuser\nuser"). When the reply ends on a role
    line, it is cut from the first role line after which no line is longer
    than a few words.
    """
    lines = text.rstrip().splitlines()
    if not lines or not _ROLE_LINE.fullmatch(lines[-1]):
        return text
    for match in _ROLE_LINE.finditer(text):
        rest = text[match.end() :]
        if all(len(line.strip()) <= 30 for line in rest.splitlines()):
            return text[: match.start()].rstrip()
    return text


def strip_tool_call_text(content: str) -> str:
    content = _TOOL_CALL_BLOCK.sub("", content)
    return content.replace(TOOL_CALL_CLOSE, "").strip()


class ToolCallTextFilter:
    """Hides ``<tool_call>...</tool_call>`` spans from streamed text.

    Text that might be the start of a tag is held back until it can be decided.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buffer += text
        out: list[str] = []
        while self._buffer:
            if self._inside:
                end = self._buffer.find(TOOL_CALL_CLOSE)
                if end == -1:
                    keep = _partial_suffix(self._buffer, TOOL_CALL_CLOSE)
                    self._buffer = self._buffer[len(self._buffer) - keep :]
                    break
                self._buffer = self._buffer[end + len(TOOL_CALL_CLOSE) :]
                self._inside = False
                continue
            # A stray closing tag (the NPU backend sometimes repeats it).
            if self._buffer.startswith(TOOL_CALL_CLOSE):
                self._buffer = self._buffer[len(TOOL_CALL_CLOSE) :]
                continue
            start = self._buffer.find("<")
            if start == -1:
                out.append(self._buffer)
                self._buffer = ""
                break
            out.append(self._buffer[:start])
            self._buffer = self._buffer[start:]
            if self._buffer.startswith(TOOL_CALL_OPEN):
                self._buffer = self._buffer[len(TOOL_CALL_OPEN) :]
                self._inside = True
                continue
            if _could_become_tag(self._buffer):
                break
            out.append(self._buffer[0])
            self._buffer = self._buffer[1:]
        return "".join(out)

    def flush(self) -> str:
        text = "" if self._inside else self._buffer
        self._buffer = ""
        self._inside = False
        return text


class ThinkingFilter:
    """Splits a streamed reply into thinking and answer.

    Thinking runs from a ``<think>`` that starts the reply to the first
    ``</think>``. With ``opened`` the reply is thinking from its first
    character, as it is when the chat template has already written the opening
    tag. Text that might be part of a tag is held back until it can be decided.
    """

    def __init__(self, opened: bool = False) -> None:
        self._opened = opened
        self._held = ""
        self._thinking: bool | None = None  # None until the start is decided

    def feed(self, text: str) -> tuple[str, str]:
        """Returns the (thinking, answer) text that can be shown now."""
        if self._thinking is False:
            return "", text
        self._held += text
        if self._thinking is None:
            start = self._held.lstrip()
            if start.startswith(THINK_OPEN):
                self._thinking, self._held = True, start[len(THINK_OPEN) :]
            elif THINK_OPEN.startswith(start):
                return "", ""  # nothing yet, or what may become the tag
            elif self._opened:
                self._thinking = True
            else:
                self._thinking, answer, self._held = False, self._held, ""
                return "", answer
        thinking, tag, answer = self._held.partition(THINK_CLOSE)
        if tag:
            self._thinking, self._held = False, ""
            return thinking, answer
        keep = _partial_suffix(self._held, THINK_CLOSE)
        thinking = self._held[: len(self._held) - keep]
        self._held = self._held[len(self._held) - keep :]
        return thinking, ""

    def flush(self) -> tuple[str, str]:
        """The (thinking, answer) text still held back when the stream ends."""
        held, self._held = self._held, ""
        thinking = self._opened if self._thinking is None else self._thinking
        return (held, "") if thinking else ("", held)


class HarmonyTextFilter:
    """Shows only the ``final`` channel of a streamed Harmony reply."""

    def __init__(self) -> None:
        self._text = ""
        self._shown = 0

    def feed(self, text: str) -> str:
        self._text += text
        # Hold back a possible partial "<|..." marker at the end.
        cut = self._text.rfind("<|")
        complete = (
            self._text if cut == -1 or "|>" in self._text[cut:] else (self._text[:cut])
        )
        answer = parse_harmony(complete)[1]
        new = answer[self._shown :]
        self._shown = len(answer)
        return new

    def flush(self) -> str:
        answer = parse_harmony(self._text)[1]
        return answer[self._shown :]


def _could_become_tag(text: str) -> bool:
    return any(
        tag.startswith(text) and len(text) < len(tag)
        for tag in (TOOL_CALL_OPEN, TOOL_CALL_CLOSE)
    )


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of text that is a proper prefix of tag."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


class LemonadeClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        debug_log: Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.debug_log = debug_log
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> LemonadeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- server info ---------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._get_json("/health")

    def list_models(self) -> list[dict[str, Any]]:
        data = self._get_json("/models").get("data")
        return (
            [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []
        )

    def model_info(self, model: str) -> dict[str, Any]:
        return self._get_json(f"/models/{model}")

    def unload(self) -> None:
        """Unload every model, so the next load has the most memory to work with."""
        try:
            response = self._http.post("/unload", json={})
        except httpx.HTTPError as exc:
            raise LemonadeError(
                f"Cannot reach Lemonade at {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise LemonadeError(_error_message(response.status_code, response.text))

    def _get_json(self, path: str) -> dict[str, Any]:
        try:
            response = self._http.get(path)
        except httpx.HTTPError as exc:
            raise LemonadeError(
                f"Cannot reach Lemonade at {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise LemonadeError(_error_message(response.status_code, response.text))
        try:
            result = response.json()
        except ValueError as exc:
            raise LemonadeError(
                f"{self.base_url}{path} did not answer with JSON; is something other "
                "than Lemonade using that port?"
            ) from exc
        if not isinstance(result, dict):
            raise LemonadeError(f"{self.base_url}{path} gave an unexpected answer")
        return result

    # -- chat ----------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
        repair_final_chunk: bool = False,
        options: dict[str, Any] | None = None,
        on_event: EventCallback | None = None,
    ) -> Completion:
        """Stream one completion, calling on_text with visible text as it arrives.

        options holds more request fields, such as ``top_p`` or ``stop``.
        on_event is called as each chunk arrives; an exception it raises stops
        the reply, and closing the stream stops Lemonade generating.
        """
        harmony = is_harmony_model(model)
        options = options or {}
        # Lemonade turns thinking off with enable_thinking, or thinking, false.
        thinking = options.get("enable_thinking", options.get("thinking"))
        body: dict[str, Any] = {
            **options,
            "model": model,
            "messages": flatten_tool_history(messages) if harmony else messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if tools:
            body["tools"] = tools
        self._debug(">>> REQUEST", json.dumps(body, indent=1))
        try:
            with self._http.stream("POST", "/chat/completions", json=body) as response:
                if response.status_code >= 400:
                    response.read()
                    raise LemonadeError(
                        _error_message(response.status_code, response.text)
                    )
                lines = self._debug_lines(response.iter_lines())
                return _collect_stream(
                    _sse_events(lines, on_event),
                    on_text,
                    on_reasoning,
                    repair_final_chunk,
                    harmony=harmony,
                    thinks_first=thinks_first(model) and thinking is not False,
                )
        except httpx.HTTPError as exc:
            raise LemonadeError(f"Lost connection to Lemonade: {exc}") from exc

    def _debug(self, *parts: str) -> None:
        if self.debug_log:
            with self.debug_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(parts) + "\n")

    def _debug_lines(self, lines: Iterator[str]) -> Iterator[str]:
        """Pass lines through, copying them to the debug log when there is one."""
        if self.debug_log:
            self._debug("<<< RESPONSE")
        for line in lines:
            if line and self.debug_log:
                self._debug(line)
            yield line


def _sse_events(
    lines: Iterator[str], on_event: EventCallback | None = None
) -> Iterator[dict[str, Any]]:
    for line in lines:
        if not line.startswith("data:"):
            continue
        if on_event:
            on_event()
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        if not payload:
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def _collect_stream(
    events: Iterator[dict[str, Any]],
    on_text: TextCallback | None,
    on_reasoning: TextCallback | None,
    repair_final_chunk: bool = False,
    harmony: bool = False,
    thinks_first: bool = False,
) -> Completion:
    content: list[str] = []
    reasoning: list[str] = []
    partial_calls: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    text_filter: ToolCallTextFilter | HarmonyTextFilter | None = None
    thinking_filter: ThinkingFilter | None = None
    checked = {"content": 0, "reasoning": 0}

    def show(thinking: str, answer: str) -> None:
        if thinking and on_reasoning:
            on_reasoning(thinking)
        if answer and on_text:
            on_text(answer)

    def feed(visible: str) -> None:
        """Show text the first filter let through: as thinking, or as answer."""
        show(*(thinking_filter.feed(visible) if thinking_filter else ("", visible)))

    def cut_loop(parts: list[str], name: str) -> bool:
        """Trim a looping tail from parts; True when there was one."""
        total = sum(map(len, parts))
        if total - checked[name] < LOOP_CHECK_EVERY:
            return False
        checked[name] = total
        text = "".join(parts)
        if (start := loop_start(text)) is None:
            return False
        parts[:] = [text[:start]]
        return True

    for event in events:
        if "error" in event:
            error = event["error"]
            message = error.get("message", error) if isinstance(error, dict) else error
            raise LemonadeError(f"Lemonade error: {message}")
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if text := delta.get("reasoning_content"):
                reasoning.append(text)
                if on_reasoning:
                    on_reasoning(text)
            if text := delta.get("content"):
                if repair_final_chunk and choice.get("finish_reason"):
                    text = drop_repeated_token("".join(content), text)
                content.append(text)
                if text_filter is None:
                    harmony = harmony or text.lstrip().startswith(
                        ("<|channel|>", "<|start|>")
                    )
                    text_filter = (
                        HarmonyTextFilter() if harmony else ToolCallTextFilter()
                    )
                    if not harmony:
                        # A server that sent reasoning_content has already
                        # taken the thinking out of the content.
                        thinking_filter = ThinkingFilter(
                            opened=thinks_first and not reasoning
                        )
                feed(text_filter.feed(text))
            if cut_loop(content, "content") or cut_loop(reasoning, "reasoning"):
                finish_reason = REPETITION
                break
            for part in delta.get("tool_calls") or []:
                slot = partial_calls.setdefault(
                    int(part.get("index", len(partial_calls))),
                    {"id": "", "name": "", "arguments": ""},
                )
                function = part.get("function") or {}
                if part.get("id"):
                    slot["id"] = part["id"]
                if function.get("name"):
                    slot["name"] += function["name"]
                if function.get("arguments"):
                    args = function["arguments"]
                    slot["arguments"] += (
                        args if isinstance(args, str) else json.dumps(args)
                    )
        if finish_reason == REPETITION:
            break  # closing the stream stops Lemonade generating

    if text_filter:
        feed(text_filter.flush())
    if thinking_filter:
        show(*thinking_filter.flush())

    thinking, text = split_thinking("".join(content))
    harmony_calls: list[ToolCall] = []
    if HARMONY_MESSAGE in text:
        harmony_thinking, text, harmony_calls = parse_harmony(text)
        thinking = "\n".join(t for t in (thinking, harmony_thinking) if t)
    if thinking:
        reasoning.insert(0, thinking)
    calls = _finish_calls(partial_calls) or harmony_calls
    if not calls:
        calls = parse_text_tool_calls(text)
    if calls or TOOL_CALL_OPEN in text:
        text = strip_tool_call_text(text)
    text = strip_leaked_turns(text)
    return Completion(
        content=text.strip(),
        tool_calls=calls,
        reasoning="".join(reasoning),
        finish_reason=finish_reason,
        usage=usage,
    )


REPETITION = "repetition"  # finish_reason when a looping reply was cut off
LOOP_CHECK_EVERY = 256  # characters of new text between loop checks


def loop_start(
    text: str, min_chars: int = 600, min_repeats: int = 8, longest: int = 200
) -> int | None:
    """Where a loop begins when text ends in one piece repeated over and over.

    Small models sometimes get stuck ("user\n\nuser\n\n..." until the token
    limit). A loop is a piece of up to ``longest`` characters repeated across
    the last ``min_chars`` characters, and at least ``min_repeats`` times.
    Returns the index just after the first copy of the piece, or None.
    """
    for size in range(1, longest + 1):
        window = max(min_chars, min_repeats * size)
        if len(text) < window + size:
            return None
        if text[-window:] == text[-window - size : -size]:
            start = len(text) - window - size
            while start > 0 and text[start - 1] == text[start - 1 + size]:
                start -= 1
            return start + size
    return None


def drop_repeated_token(before: str, final_chunk: str, longest: int = 32) -> str:
    """Remove the repeated last token from the final chunk of an NPU stream.

    The repeat shows up as the text ending in the same piece twice; the longest
    such piece (up to a token's length) that lies inside the final chunk goes.
    Qwen models give each digit its own token, so a run of one digit loses only
    one: "10000" (from "1000") becomes "1000", not "100".
    """
    text = before + final_chunk
    for size in range(min(len(final_chunk), longest), 0, -1):
        if len(text) >= 2 * size and text[-size:] == text[-2 * size : -size]:
            piece = text[-size:]
            if piece.isdigit() and len(set(piece)) == 1:
                return final_chunk[:-1]
            return final_chunk[:-size]
    return final_chunk


def _finish_calls(partial_calls: dict[int, dict[str, str]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    seen: set[str] = set()
    for index in sorted(partial_calls):
        slot = partial_calls[index]
        if not slot["name"]:
            continue
        call_id = slot["id"]
        if not call_id or call_id == "-" or call_id in seen:
            call_id = new_call_id()
        seen.add(call_id)
        arguments, error = parse_arguments(slot["arguments"])
        calls.append(
            ToolCall(
                id=call_id,
                name=slot["name"],
                arguments=arguments,
                raw_arguments=slot["arguments"] or "{}",
                parse_error=error,
            )
        )
    return calls


def _error_message(status: int, body: str) -> str:
    try:
        error = json.loads(body).get("error", body)
    except (json.JSONDecodeError, AttributeError):
        error = body
    if isinstance(error, dict):
        error = error.get("message", error)
    return f"Lemonade returned HTTP {status}: {str(error)[:500]}"
