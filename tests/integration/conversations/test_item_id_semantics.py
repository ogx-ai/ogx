# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Item-id semantics for the Conversations API (item-id reference behavior).

These tests pin the reference behavior measured against live OpenAI
(api.openai.com, 2026-11-23). The reference rule is uniform: **client-supplied
item ids are never honored** — unknown well-formed ids are silently replaced
by server-minted ones, ids of ill-formed shape are rejected, and re-sending an
id that already exists in the target conversation is a 400.

Conversations API (POST /conversations/items):
  C1   no id                    -> server mints msg_ + 48 hex chars
  C2   unknown msg_ id          -> silently replaced by a server id
  C2b  non-msg-shaped id        -> 400 "Expected an ID that begins with 'msg'"
  C3   id from another conv     -> item copied with its ORIGINAL content
  C4   id already in same conv  -> 400 "Item already in conversation"

The responses-API half of the suite lives in
tests/integration/responses/test_item_id_semantics.py.

Targets (see fixtures/item_id_semantics.py):
  - local OGX server (default):
        pytest tests/integration/conversations/test_item_id_semantics.py --setup gpt
  - live OpenAI (reference target; no recordings needed):
        pytest tests/integration/conversations/test_item_id_semantics.py --live-openai --setup gpt
        OGX_LIVE_OPENAI=1 pytest tests/integration/conversations/test_item_id_semantics.py --text-model openai/gpt-5.4-nano

Known OGX divergences, pinned by these tests and marked
`@pytest.mark.divergence` (converted to a non-strict xfail on the local
target only — see fixtures/item_id_semantics.py):
  D1 = C2b  — no msg_ prefix validation, arbitrary ids accepted and re-minted

The marked tests run in full on the local target: their expected failures
(the divergence itself, or a missing replay recording) convert to XP instead
of failures, and they report XPASS automatically once the parity fixes land,
with no test edits. On live OpenAI no xfail is applied — they must pass.
"""

import pytest
from openai import BadRequestError, OpenAI

HEX48_A = "ab" * 24
MINTED_ID_LEN = 4 + 48  # "msg_" + 48 hex chars


def item_text(item) -> str | None:
    """Extract plain text from a message item's content (string or parts)."""
    content = getattr(item, "content", None)
    if content is None:
        return None
    if isinstance(content, str):
        return content
    return "".join(getattr(part, "text", "") or "" for part in content)


def _text_item(text: str) -> dict:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


# --- Conversations API --------------------------------------------------------


def test_conversation_no_id_server_mints(id_sem_client: OpenAI, conversation_registry: list[str]):
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    items = id_sem_client.conversations.items.create(conv.id, items=[_text_item("hello")])
    assert len(items.data) == 1
    item = items.data[0]
    assert item.id
    assert item.id.startswith("msg_")
    assert len(item.id) == MINTED_ID_LEN
    assert item_text(item) == "hello"


def test_conversation_unknown_id_replaced(id_sem_client: OpenAI, conversation_registry: list[str]):
    sent = f"msg_{HEX48_A}"
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    items = id_sem_client.conversations.items.create(
        conv.id, items=[{**_text_item("sent with unknown id"), "id": sent}]
    )
    assert len(items.data) == 1
    item = items.data[0]
    assert item.id != sent
    assert item.id.startswith("msg_")
    assert len(item.id) == MINTED_ID_LEN
    assert item_text(item) == "sent with unknown id"


@pytest.mark.divergence("D1", "OGX accepts arbitrary client ids and re-mints them instead of 400ing on shape")
def test_conversation_non_msg_id_rejected(id_sem_client: OpenAI, conversation_registry: list[str]):
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    with pytest.raises(BadRequestError) as exc:
        id_sem_client.conversations.items.create(
            conv.id, items=[{**_text_item("sent with arbitrary id"), "id": "my-arbitrary-id-123"}]
        )
    assert "begins with 'msg'" in exc.value.message


def test_conversation_id_copied_from_other_conversation(id_sem_client: OpenAI, conversation_registry: list[str]):
    src = id_sem_client.conversations.create()
    conversation_registry.append(src.id)
    created = id_sem_client.conversations.items.create(src.id, items=[_text_item("hello")])
    src_id = created.data[0].id

    dst = id_sem_client.conversations.create()
    conversation_registry.append(dst.id)
    items = id_sem_client.conversations.items.create(dst.id, items=[{**_text_item("content sent for B"), "id": src_id}])
    assert len(items.data) == 1
    item = items.data[0]
    assert item.id == src_id
    # the source item's original content wins over the re-sent content
    assert item_text(item) == "hello"


def test_conversation_duplicate_id_same_conversation_rejected(id_sem_client: OpenAI, conversation_registry: list[str]):
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    created = id_sem_client.conversations.items.create(conv.id, items=[_text_item("hello")])
    item_id = created.data[0].id

    with pytest.raises(BadRequestError) as exc:
        id_sem_client.conversations.items.create(
            conv.id, items=[{**_text_item("attempted replacement"), "id": item_id}]
        )
    assert "Item already in conversation" in exc.value.message
    # the stored item is unchanged
    stored = [it for it in id_sem_client.conversations.items.list(conv.id).data if it.id == item_id]
    assert len(stored) == 1
    assert item_text(stored[0]) == "hello"
