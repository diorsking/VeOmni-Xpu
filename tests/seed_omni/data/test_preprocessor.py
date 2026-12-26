"""Tests for ``seedomni_transform``, ``SeedOmniCollator``, and ``ModulePreprocessorBase`` contracts."""

from __future__ import annotations

import io
import json
import pickle

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.dataset import get_length_by_labels_fn, get_length_fn
from veomni.data.seed_omni.collator import SeedOmniCollator
from veomni.data.seed_omni.preprocess import conv_preprocess
from veomni.data.seed_omni.seedomni_transform import (
    _build_conversation_list,
    process_seedomni_cached_example,
    process_seedomni_example,
)
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.chat_template import DeepseekV41ChatTemplate
from veomni.models.seed_omni.modules.module_processing_base import ModulePreprocessorBase
from veomni.models.seed_omni.processing_omni import OmniProcessor
from veomni.models.seed_omni.utils.conversation import (
    _IMG_TAG_KEY,
    _OMNI_TOKEN_LEN,
    ConversationItem,
    iter_desired_items,
)
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _DummyImageNormalizePreprocessor(ModulePreprocessorBase):
    """Picklable test preprocessor that normalizes user images and appends a per-sample dummy anchor."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16, patch_size: int = 2) -> None:
        self.dtype = dtype
        self.patch_size = patch_size

    def preprocess_conversations(
        self, conversation_list: list[list[ConversationItem]], inference: bool = False, **kwargs
    ) -> None:
        del kwargs
        for sample in conversation_list:
            user_images = [
                it for it in iter_desired_items([sample], types=["image"], roles=["user"]) if not it.is_dummy
            ]
            if user_images:
                for item in user_images:
                    item.value = item.value.to(dtype=self.dtype) / 255.0
                    h, w = item.value.shape[-2], item.value.shape[-1]
                    item.meta[_OMNI_TOKEN_LEN] = (h // self.patch_size) * (w // self.patch_size)
            elif not inference:
                sample.append(
                    ConversationItem(
                        type="image",
                        value=torch.zeros(3, 4, 4, dtype=self.dtype),
                        role="user",
                        is_dummy=True,
                        meta={_IMG_TAG_KEY: "und", _OMNI_TOKEN_LEN: 4},
                    )
                )


class _DummyTextTokenizePreprocessor(ModulePreprocessorBase):
    """Picklable test text preprocessor that converts text strings to token tensors with labels and _omni_token_len."""

    def preprocess_conversations(
        self, conversation_list: list[list[ConversationItem]], inference: bool = False, **kwargs
    ) -> None:
        del inference, kwargs
        for sample in conversation_list:
            for item in sample:
                if item.type != "text" or item.is_dummy:
                    continue
                token_ids = torch.tensor([ord(ch) for ch in str(item.value)], dtype=torch.long)
                item.value = token_ids
                item.meta["attention_mask"] = torch.ones_like(token_ids)
                item.meta["labels"] = (
                    token_ids.clone() if item.role == "assistant" else torch.full_like(token_ids, -100)
                )
                item.meta[_OMNI_TOKEN_LEN] = int(token_ids.numel())


def _png_bytes(width: int = 8, height: int = 8) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_collator_strict_key_alignment_rejects_mismatched_sample_keys():
    collator = SeedOmniCollator()
    features = [
        {"conversation_list": [ConversationItem(type="text", value="a", role="user")], "ds_idx": 0},
        {"conversation_list": [ConversationItem(type="text", value="b", role="user")]},
    ]
    with pytest.raises(ValueError, match="sample 1 has keys"):
        collator(features)


def test_collator_preserves_mixed_resolution_images_without_stacking():
    """Mixed-resolution images survive preprocessing and collation unstacked and normalized per item."""
    pre = _DummyImageNormalizePreprocessor(dtype=torch.bfloat16)
    reloaded_pre = pickle.loads(pickle.dumps(pre))
    processor = OmniProcessor({"vision": reloaded_pre})
    collator = SeedOmniCollator()

    small_img = torch.randint(0, 255, (3, 14, 14), dtype=torch.uint8)
    wide_img = torch.randint(0, 255, (3, 28, 42), dtype=torch.uint8)
    tall_img = torch.randint(0, 255, (3, 56, 20), dtype=torch.uint8)

    features = [
        {
            **processor.preprocess(
                [
                    ConversationItem(type="image", value=small_img, role="user"),
                    ConversationItem(type="image", value=wide_img, role="user"),
                    ConversationItem(type="text", value="compare these", role="user"),
                ]
            ),
            "ds_idx": 0,
        },
        {
            **processor.preprocess(
                [
                    ConversationItem(type="image", value=tall_img, role="user"),
                    ConversationItem(type="text", value="describe this", role="user"),
                ]
            ),
            "ds_idx": 1,
        },
    ]

    batch = collator(features)

    assert set(batch.keys()) == {"conversation_list", "ds_idx"}
    assert batch["ds_idx"] == [0, 1]
    s0_imgs = [it.value for it in batch["conversation_list"][0] if it.type == "image"]
    s1_imgs = [it.value for it in batch["conversation_list"][1] if it.type == "image"]
    assert [tuple(t.shape) for t in s0_imgs] == [(3, 14, 14), (3, 28, 42)]
    assert [tuple(t.shape) for t in s1_imgs] == [(3, 56, 20)]
    assert all(t.dtype == torch.bfloat16 for t in [*s0_imgs, *s1_imgs])


def test_module_preprocessor_appends_per_sample_dummy_when_modality_absent():
    processor = OmniProcessor({"vision": _DummyImageNormalizePreprocessor(dtype=torch.bfloat16)})
    collator = SeedOmniCollator()
    features = [
        processor.preprocess([ConversationItem(type="text", value="hi", role="user")]),
        processor.preprocess([ConversationItem(type="text", value="yo", role="user")]),
    ]

    batch = collator(features)

    dummies = [
        it for it in iter_desired_items(batch["conversation_list"], types=["image"], roles=["user"]) if it.is_dummy
    ]
    assert len(dummies) == 2
    assert dummies[0] is batch["conversation_list"][0][-1]
    assert dummies[1] is batch["conversation_list"][1][-1]
    assert all(d.value.shape == (3, 4, 4) and d.meta[_OMNI_TOKEN_LEN] == 4 for d in dummies)


def test_seedomni_transform_runs_processor_and_supports_dyn_bsz_lengths():
    processor = OmniProcessor(
        {
            "vision": _DummyImageNormalizePreprocessor(dtype=torch.bfloat16, patch_size=2),
            "text": _DummyTextTokenizePreprocessor(),
        }
    )

    # 1) Image + text sample via process_seedomni_example (8x8 image -> 16 tokens; "hi" -> 2 user tokens; "ok!" -> 3 assistant tokens).
    mm_example = {
        "source_name": "sharegpt4v_sft",
        "images": [_png_bytes(8, 8)],
        "conversations": [
            {"from": "human", "value": "<image>hi"},
            {"from": "gpt", "value": "ok!"},
        ],
    }
    (mm_sample,) = process_seedomni_example(mm_example, processor=processor)
    assert get_length_fn(mm_sample) == 16 + 2 + 3
    assert get_length_by_labels_fn(mm_sample) == 3

    # 2) Text-only cached sample via process_seedomni_cached_example (vision appends 4-token dummy; "abcd" -> 4 user; "ef" -> 2 assistant).
    cached_row = {
        "conversation_list": pickle.dumps(
            [
                ConversationItem(type="text", value="abcd", role="user"),
                ConversationItem(type="text", value="ef", role="assistant"),
            ]
        )
    }
    (cached_sample,) = process_seedomni_cached_example(cached_row, processor=processor)
    # Total includes the 4-token dummy; effective excludes dummy and user prompt.
    assert get_length_fn(cached_sample) == 4 + 2 + 4
    assert get_length_by_labels_fn(cached_sample) == 2


class _DummyDeepseekTokenizer:
    unk_token_id = 0

    @staticmethod
    def convert_tokens_to_ids(token):
        del token
        return None


def _render_deepseek_openai(messages, tools=None, thinking_mode="chat", history_drop_rate=0.0):
    example = {"id": "tool-sample", "messages": messages, "tools": json.dumps(tools or [])}
    constructed, media = conv_preprocess("deepseek_v41_openai_sft", example, example)
    assert media == {}
    sample = _build_conversation_list(constructed)
    template = DeepseekV41ChatTemplate(
        _DummyDeepseekTokenizer(),
        thinking_mode=thinking_mode,
        history_reasoning_drop_rate=history_drop_rate,
    )
    parts = template.apply_chat_template(sample)
    text = "".join(str(item.value) for item in parts if item.type == "text")
    return text, sample


def test_deepseek_v41_openai_sft_preserves_tool_schema_calls_and_results():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_poi",
                "description": "Search places",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    messages = [
        {"role": "user", "content": "找深圳汽修"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_poi",
                        "arguments": '{"city": "深圳市", "keyword": "汽车维修", "top_k": 5}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
        {"role": "assistant", "content": "找到了"},
    ]

    text, sample = _render_deepseek_openai(messages, tools=tools)

    assert sample[0].role == "system"
    assert sample[0].meta["tools"] == tools
    assert not any(item.role == "tool" for item in sample)
    assert any(item.meta.get("tool_calls") for item in sample)
    assert any(item.meta.get("tool_result") == '{"ok": true}' for item in sample)
    assert "## Tools" in text
    assert '<｜DSML｜ invoke name="search_poi">' in text
    assert 'name="city" string="true">深圳市</｜DSML｜ parameter>' in text
    assert 'name="top_k" string="false">5</｜DSML｜ parameter>' in text
    assert '<tool_result>{"ok": true}</tool_result>' in text
    assert text.endswith("找到了<｜end▁of▁sentence｜>")


def test_deepseek_v41_tool_results_do_not_start_a_new_user_turn():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "a1",
            "reasoning_content": "first-reasoning",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        {"role": "assistant", "content": "a2", "reasoning_content": "second-reasoning"},
    ]

    text, _ = _render_deepseek_openai(
        messages,
        thinking_mode="thinking",
        history_drop_rate=1.0,
    )

    # Both assistants follow the same real user question. A tool-only user turn
    # must not make the first one look like history whose reasoning is dropped.
    assert "first-reasoning" in text
    assert "second-reasoning" in text
    assert "<tool_result>result</tool_result>" in text


def test_length_fns_size_a_packed_sample_by_its_packed_tensors():
    """A packed sample has no carrier, no `input_ids` and no `attention_mask`, so
    the generic branches cannot size it and dynamic batching would count it as one
    token. Read the packed tensors instead."""
    labels = torch.full((1, 40), IGNORE_INDEX, dtype=torch.long)
    labels[0, 10:22] = 7  # 12 supervised tokens
    packed = {
        "packed_input_ids": torch.zeros(1, 40, dtype=torch.long),
        "packed_labels": labels,
    }
    assert get_length_fn(packed) == 40
    assert get_length_by_labels_fn(packed) == 12
