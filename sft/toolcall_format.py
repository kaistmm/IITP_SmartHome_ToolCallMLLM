"""Qwen2.5 (Hermes-style) tool-calling chat format for the SimuHome ShareGPT trajectories.

Shared by the training, inference, and merge scripts. The format follows the official
Qwen2.5-Instruct chat template (the Qwen2.5-Omni checkpoint ships a template without the
tool blocks, so we render the text ourselves to get exact control over loss masking):

    <|im_start|>system
    {system}

    # Tools
    ... <tools>{json per line}</tools> ...<|im_end|>
    <|im_start|>user
    {query}<|im_end|>
    <|im_start|>assistant
    <tool_call>
    {"name": ..., "arguments": {...}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    {observation}
    </tool_response><|im_end|>
    <|im_start|>assistant
    {final answer}<|im_end|>

Only assistant turns (tool calls + final answer, including <|im_end|>) receive loss.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Iterable

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

TOOLS_HEADER = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)
TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)


@dataclass
class Segment:
    text: str
    trainable: bool


def _as_tool_list(tools: Any) -> list[dict[str, Any]]:
    if tools is None or tools == "":
        return []
    if isinstance(tools, str):
        tools = json.loads(tools)
    if isinstance(tools, dict):
        tools = [tools]
    out = []
    for t in tools:
        if "function" in t and t.get("type") == "function":
            out.append(t)
        else:
            out.append({"type": "function", "function": t})
    return out


def render_system(system: str, tools: Any) -> str:
    """System turn text (without <|im_start|>/<|im_end|> wrapper)."""
    tool_list = _as_tool_list(tools)
    text = system or ("You are a helpful assistant." if not tool_list else "")
    if tool_list:
        lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tool_list)
        text = text + TOOLS_HEADER + lines + TOOLS_FOOTER
    return text


def render_tool_call(value: str) -> str:
    """ShareGPT function_call value -> <tool_call> block (re-serialised compactly)."""
    try:
        payload = json.loads(value)
        if isinstance(payload, dict) and "name" in payload:
            payload = {"name": payload["name"], "arguments": payload.get("arguments", {})}
        body = json.dumps(payload, ensure_ascii=False)
    except json.JSONDecodeError:
        body = value.strip()
    return f"<tool_call>\n{body}\n</tool_call>"


def render_tool_response(value: str) -> str:
    return f"<tool_response>\n{value.strip()}\n</tool_response>"


def sharegpt_to_segments(example: dict[str, Any]) -> list[Segment]:
    """Convert one LLaMA-Factory ShareGPT tool-calling record into masked text segments.

    Roles: human -> user, observation -> user (tool_response), function_call -> assistant
    (tool_call), gpt -> assistant. Consecutive same-side messages are merged into one turn.
    """
    convs = example["conversations"]
    segs: list[Segment] = [
        Segment(f"{IM_START}system\n{render_system(example.get('system', ''), example.get('tools'))}{IM_END}\n", False)
    ]

    # group consecutive messages by side (user-side vs assistant-side)
    groups: list[tuple[str, list[dict[str, str]]]] = []
    for m in convs:
        side = "assistant" if m["from"] in ("gpt", "function_call") else "user"
        if groups and groups[-1][0] == side:
            groups[-1][1].append(m)
        else:
            groups.append((side, [m]))

    for side, msgs in groups:
        if side == "user":
            parts = []
            for m in msgs:
                parts.append(render_tool_response(m["value"]) if m["from"] == "observation" else m["value"].strip())
            segs.append(Segment(f"{IM_START}user\n" + "\n".join(parts) + f"{IM_END}\n", False))
        else:
            parts = []
            for m in msgs:
                parts.append(render_tool_call(m["value"]) if m["from"] == "function_call" else m["value"].strip())
            segs.append(Segment(f"{IM_START}assistant\n", False))
            segs.append(Segment("\n".join(parts) + f"{IM_END}\n", True))
    return segs


def render_text(segments: Iterable[Segment]) -> str:
    return "".join(s.text for s in segments)


def encode_segments(segments: list[Segment], tokenizer, cutoff_len: int | None = None):
    """Tokenise segments; labels are -100 on non-trainable segments.

    Returns (input_ids, labels, overflow) where overflow is True when truncation happened.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    for s in segments:
        ids = tokenizer(s.text, add_special_tokens=False)["input_ids"]
        input_ids.extend(ids)
        labels.extend(ids if s.trainable else [-100] * len(ids))
    overflow = cutoff_len is not None and len(input_ids) > cutoff_len
    if overflow:
        input_ids, labels = input_ids[:cutoff_len], labels[:cutoff_len]
    return input_ids, labels, overflow


def build_generation_prompt(query: str, system: str, tools: Any, history: list[dict[str, str]] | None = None) -> str:
    """Prompt text for inference: system + user (+ optional ShareGPT history) + assistant header."""
    convs = [{"from": "human", "value": query}] + list(history or [])
    segs = sharegpt_to_segments({"conversations": convs, "system": system, "tools": tools})
    return render_text(segs) + f"{IM_START}assistant\n"


def _is_lfs_pointer(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def load_qwen_tokenizer(model_path: str):
    """AutoTokenizer that survives a git-LFS-pointer tokenizer.json (rebuilds from vocab/merges)."""
    from transformers import AutoTokenizer

    kwargs = {}
    tj = os.path.join(model_path, "tokenizer.json")
    if _is_lfs_pointer(tj) or (os.path.exists(tj) and os.path.getsize(tj) < 10_000):
        kwargs["from_slow"] = True
    tok = AutoTokenizer.from_pretrained(model_path, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract {"name", "arguments"} dicts from <tool_call> blocks in a generation."""
    calls = []
    start, end = "<tool_call>", "</tool_call>"
    pos = 0
    while True:
        i = text.find(start, pos)
        if i < 0:
            break
        j = text.find(end, i)
        body = text[i + len(start): j if j >= 0 else None].strip()
        try:
            calls.append(json.loads(body))
        except json.JSONDecodeError:
            calls.append({"raw": body})
        if j < 0:
            break
        pos = j + len(end)
    return calls
