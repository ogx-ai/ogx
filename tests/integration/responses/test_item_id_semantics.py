# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Item-id semantics for the Responses API (item-id reference behavior).

These tests pin the reference behavior measured against live OpenAI
(api.openai.com, 2026-11-23). The reference rule is uniform: **client-supplied
item ids are never honored** — unknown well-formed ids are silently replaced
by server-minted ones, ids of ill-formed shape are rejected, and re-sending an
id that already exists (in the `previous_response_id` chain or in the target
conversation) is a 400.

Responses API (POST /responses):
  R0a  string input, no ids           -> stored user item carries a minted msg_ id
  R0b  list input, no ids             -> each stored user item carries a minted msg_ id
  R1   unknown client id in input      -> replaced (visible via input_items)
  R2   re-send id from previous_response_id chain -> 400 "Duplicate item found"
  R3   conversation= + unknown client id -> replaced; the mirror uses the new id
  R4   conversation= + re-send live conv item id  -> 400 "Duplicate item found"

The conversations-API half of the suite lives in
tests/integration/conversations/test_item_id_semantics.py.

Targets (see fixtures/item_id_semantics.py):
  - local OGX server (default):
        pytest tests/integration/responses/test_item_id_semantics.py --setup gpt
  - live OpenAI (reference target; no recordings needed):
        pytest tests/integration/responses/test_item_id_semantics.py --live-openai --setup gpt
        OGX_LIVE_OPENAI=1 pytest tests/integration/responses/test_item_id_semantics.py --text-model openai/gpt-5-nano

Known OGX divergences, pinned by these tests and marked
`@pytest.mark.divergence` (converted to a non-strict xfail on the local
target only — see fixtures/item_id_semantics.py):
  D2 = R1/R3 — client ids kept verbatim instead of replaced
  D3 = R2    — silent duplication in the stored input chain instead of 400
  D5 = R4    — silent skip in the conversation mirror instead of 400
  D6 = R0b  — list-input messages stored with id: null (dead mint check, #7057)

The marked tests run in full on the local target: their expected failures
(the divergence itself, or a missing replay recording) convert to XP instead
of failures, and they report XPASS automatically once the parity fixes land,
with no test edits. On live OpenAI no xfail is applied — they must pass.
"""

import pytest
from openai import BadRequestError, OpenAI

from tests.integration.fixtures.item_id_semantics import is_live_openai

HEX48_B = "cd" * 24
HEX48_C = "ef" * 24
MINTED_ID_LEN = 4 + 48  # "msg_" + 48 hex chars


def item_text(item) -> str | None:
    """Extract plain text from a message item's content (string or parts)."""
    content = getattr(item, "content", None)
    if content is None:
        return None
    if isinstance(content, str):
        return content
    return "".join(getattr(part, "text", "") or "" for part in content)


def user_item(items):
    """The user-role item among conversation/response input items."""
    return next(it for it in items if getattr(it, "role", None) == "user")


def _live_model(request, text_model_id: str) -> str:
    """Model name for the target.

    The suite carries provider-prefixed ids (e.g. openai/gpt-5-nano); live
    OpenAI takes the bare model name, so the prefix is stripped there. Runs
    without a configured text model are skipped by the suite's
    skip_if_no_model fixture before the test body executes.
    """
    if is_live_openai(request.config) and text_model_id.startswith("openai/"):
        return text_model_id.split("/", 1)[1]
    return text_model_id


# --- Responses API --------------------------------------------------------------


def test_responses_input_without_id_string_mints(request, id_sem_client: OpenAI, text_model_id: str):
    """R0a: string input — the stored user item carries a server-minted id."""
    resp = id_sem_client.responses.create(model=_live_model(request, text_model_id), input="hi")
    item = user_item(id_sem_client.responses.input_items.list(resp.id).data)
    assert item.id
    assert item.id.startswith("msg_")
    assert item_text(item) == "hi"


@pytest.mark.divergence(
    "D6",
    "OGX stores list-input messages with id: null — the mint check in "
    "_prepare_input_items_for_storage is dead because OpenAIResponseMessage.id "
    "defaults to None, so 'id' is always present in model_dump() (#7057)",
)
def test_responses_input_without_id_list_mints(request, id_sem_client: OpenAI, text_model_id: str):
    """R0b: list input without ids — every stored user item carries a minted id."""
    resp = id_sem_client.responses.create(
        model=_live_model(request, text_model_id),
        input=[{"role": "user", "content": "Hi"}, {"role": "user", "content": "Answer briefly."}],
    )
    users = [it for it in id_sem_client.responses.input_items.list(resp.id).data if getattr(it, "role", None) == "user"]
    assert len(users) == 2
    for user in users:
        assert user.id, "list-input message was stored without an id"
        assert user.id.startswith("msg_")


@pytest.mark.divergence(
    "D2", "OGX keeps client-supplied ids verbatim in the stored response input instead of replacing them"
)
def test_responses_unknown_input_id_replaced(request, id_sem_client: OpenAI, text_model_id: str):
    sent = f"msg_{HEX48_B}"
    resp = id_sem_client.responses.create(
        model=_live_model(request, text_model_id), input=[{"role": "user", "id": sent, "content": "hi"}]
    )
    item = user_item(id_sem_client.responses.input_items.list(resp.id).data)
    assert item.id != sent
    assert item.id.startswith("msg_")
    assert item_text(item) == "hi"


@pytest.mark.divergence("D3", "OGX silently duplicates the item in the stored input chain instead of 400ing")
def test_responses_resend_id_from_previous_response_rejected(request, id_sem_client: OpenAI, text_model_id: str):
    model = _live_model(request, text_model_id)
    resp1 = id_sem_client.responses.create(
        model=model,
        input=[{"role": "user", "content": "My favorite color is GREEN. Do not state the color, just acknowledge."}],
    )
    prior = user_item(id_sem_client.responses.input_items.list(resp1.id).data)
    assert prior.id

    with pytest.raises(BadRequestError) as exc:
        id_sem_client.responses.create(
            model=model,
            previous_response_id=resp1.id,
            input=[
                {"role": "user", "id": prior.id, "content": "My favorite color is BLUE."},
                {"role": "user", "content": "What is my favorite color, according to my message?"},
            ],
        )
    assert "Duplicate item found with id" in exc.value.message


@pytest.mark.divergence(
    "D2",
    "OGX keeps client-supplied ids verbatim (in the response input and the conversation mirror) instead of replacing them",
)
def test_responses_conversation_unknown_input_id_replaced(
    request, id_sem_client: OpenAI, conversation_registry: list[str], text_model_id: str
):
    sent = f"msg_{HEX48_C}"
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    resp = id_sem_client.responses.create(
        model=_live_model(request, text_model_id),
        conversation=conv.id,
        input=[{"role": "user", "id": sent, "content": "hi"}],
    )
    resp_item = user_item(id_sem_client.responses.input_items.list(resp.id).data)
    assert resp_item.id != sent
    assert resp_item.id.startswith("msg_")
    # the conversation mirror holds the replaced id, not the client's
    conv_users = [
        it for it in id_sem_client.conversations.items.list(conv.id).data if getattr(it, "role", None) == "user"
    ]
    assert len(conv_users) == 1
    assert conv_users[0].id == resp_item.id


@pytest.mark.divergence("D5", "OGX silently skips the duplicate in the conversation mirror instead of 400ing")
def test_responses_conversation_resend_existing_item_id_rejected(
    request, id_sem_client: OpenAI, conversation_registry: list[str], text_model_id: str
):
    model = _live_model(request, text_model_id)
    conv = id_sem_client.conversations.create()
    conversation_registry.append(conv.id)
    id_sem_client.responses.create(model=model, conversation=conv.id, input=[{"role": "user", "content": "hi"}])
    live = user_item(id_sem_client.conversations.items.list(conv.id).data)

    with pytest.raises(BadRequestError) as exc:
        id_sem_client.responses.create(
            model=model,
            conversation=conv.id,
            input=[
                {"role": "user", "id": live.id, "content": "resent via responses"},
                {
                    "role": "user",
                    "content": "and a follow-up question: how many messages have I sent in this conversation?",
                },
            ],
        )
    assert "Duplicate item found with id" in exc.value.message
