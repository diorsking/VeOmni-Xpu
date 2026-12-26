"""OpenAI-shaped SFT rows for DeepSeek-V4.1, including tool conversations."""

from __future__ import annotations

import json
from typing import Any

from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_META_KEYS = (
    "response_format",
    "reasoning_content",
    "wo_eos",
    "loss_mask",
    "thinking_mode",
    "reasoning_effort",
)


def _json_field(value: Any, field: str, sample_id: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        return value
    if not value.strip():
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sample {sample_id!r} has invalid JSON in {field!r}") from exc


def _text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, dict):
                parts.append(f"[Unsupported {block.get('type')}]")
            else:
                parts.append(str(block))
        return "\n\n".join(parts)
    return str(content)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("deepseek_v41_openai_sft")
def deepseek_v41_openai_sft_preprocess(conversations, example, **kwargs):
    """Map OpenAI messages to the DeepSeek-V4.1 SeedOmni carrier.

    Tool schemas live on a system item's ``tools`` meta, calls on the assistant
    item's ``tool_calls`` meta, and tool results become user items whose
    ``tool_result`` meta is rendered as ``<tool_result>...</tool_result>``.
    Consecutive tool results are ordered by the preceding assistant's call ids.
    """
    del kwargs
    messages = conversations["messages"] if isinstance(conversations, dict) else conversations
    sample_id = example.get("id") if isinstance(example, dict) else None
    tools = _json_field(example.get("tools"), "tools", sample_id)
    tools_attached = False
    constructed = []
    tool_order: dict[str, int] = {}
    index = 0

    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "tool":
            results = []
            while index < len(messages) and messages[index].get("role") == "tool":
                results.append(messages[index])
                index += 1
            results.sort(key=lambda item: tool_order.get(item.get("tool_call_id") or "", 0))
            for result in results:
                content = _text_content(result.get("content"))
                constructed.append(["user", ("text", content, {"tool_result": content})])
            continue

        if role not in ("system", "user", "assistant"):
            raise ValueError(f"sample {sample_id!r} has unsupported role {role!r}")

        meta = {key: message[key] for key in _META_KEYS if message.get(key) is not None}
        if role == "assistant":
            calls = _json_field(message.get("tool_calls"), "tool_calls", sample_id) or []
            if calls:
                meta["tool_calls"] = calls
            tool_order = {
                str(call.get("id") or call.get("function", {}).get("id") or ""): position
                for position, call in enumerate(calls)
            }
        else:
            tool_order = {}

        if role == "system" and tools and not tools_attached:
            meta["tools"] = tools
            tools_attached = True

        constructed.append([role, ("text", _text_content(message.get("content")), meta)])
        index += 1

    if tools and not tools_attached:
        constructed.insert(0, ["system", ("text", "", {"tools": tools})])
    if not constructed:
        raise ValueError(f"sample {sample_id!r} has no messages")

    return constructed, {}
