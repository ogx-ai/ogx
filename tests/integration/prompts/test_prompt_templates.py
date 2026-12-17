# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Prompt template expansion tests against the mock echo backend.

The Responses-API prompt object is expanded inside OGX (the builtin responses
implementation turns the template plus variables into a system message) and
sent to the provider as an ordinary chat-completions request. The mock lane
(``--suite prompts --setup mock``) makes that wire observable: the in-repo
mock backend (scripts/mock_backend.py) echoes the system message it receives
after its fixed sentinel, so each test asserts on what OGX actually sent to
the provider — deterministically, with no model in the loop and no
recordings. The suite runs live (inference_mode is set in ci_matrix.json)
for the same reason. These run only on the mock setup.
"""

import pytest


def text_var(value: str) -> dict:
    """Helper to create a text variable value for prompt substitution."""
    return {"type": "input_text", "text": value}


def _assert_echo(response, mock_sentinel: str, expected_system: str) -> None:
    """The reply must carry the sentinel (round-trip) and the exact expanded
    system message (wire-level expansion), with no unexpanded template marker."""
    assert response.prompt is not None
    assert mock_sentinel in response.output_text
    assert expected_system in response.output_text
    assert "{{" not in response.output_text


def test_basic_prompt_template(responses_client_with_prompts, text_model_id, mock_sentinel):
    """Template variables are expanded into the system message the provider receives."""
    client = responses_client_with_prompts

    prompt = client.prompts.create(prompt="You are a {{ role }} assistant.", variables=["role"])

    assert prompt.prompt_id.startswith("pmpt_")
    assert prompt.version == 1
    assert prompt.variables == ["role"]

    response = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "What is your role?"}],
        prompt={"id": prompt.prompt_id, "variables": {"role": text_var("helpful")}},
        stream=False,
    )

    assert response.prompt.id == prompt.prompt_id
    assert "role" in response.prompt.variables.keys()
    _assert_echo(response, mock_sentinel, "You are a helpful assistant.")


def test_multi_variable_prompt_template(responses_client_with_prompts, text_model_id, mock_sentinel):
    """A template with multiple variables expands in full on the provider wire."""
    client = responses_client_with_prompts

    prompt_text = (
        "You are a {{ role }} assistant specializing in {{ domain }}.  "
        "Your responsibilities include {{ responsibility1 }} and {{ responsibility2 }}.  "
        "Always maintain a {{ tone }} tone."
    )
    expected = (
        "You are a technical support assistant specializing in software engineering.  "
        "Your responsibilities include debugging code and answering questions.  "
        "Always maintain a professional tone."
    )

    prompt = client.prompts.create(
        prompt=prompt_text, variables=["role", "domain", "responsibility1", "responsibility2", "tone"]
    )

    response = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "What do you do?"}],
        prompt={
            "id": prompt.prompt_id,
            "variables": {
                "role": text_var("technical support"),
                "domain": text_var("software engineering"),
                "responsibility1": text_var("debugging code"),
                "responsibility2": text_var("answering questions"),
                "tone": text_var("professional"),
            },
        },
        stream=False,
    )

    _assert_echo(response, mock_sentinel, expected)


def test_prompt_template_no_variables(responses_client_with_prompts, text_model_id, mock_sentinel):
    """A template without variables is sent verbatim as the system message."""
    client = responses_client_with_prompts

    prompt = client.prompts.create(prompt="You are a helpful assistant.", variables=[])

    response = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Hello"}],
        prompt={"id": prompt.prompt_id},
        stream=False,
    )

    _assert_echo(response, mock_sentinel, "You are a helpful assistant.")


def test_multi_version_prompt_template(responses_client_with_prompts, text_model_id, mock_sentinel):
    """Version selection picks the right template version for the wire."""
    client = responses_client_with_prompts

    prompt_v1 = client.prompts.create(
        prompt="You are a formal assistant. Always begin your response with 'Formal response:' and a professional tone.",
        variables=[],
    )
    assert prompt_v1.version == 1

    response_v1 = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Tell me about Python."}],
        prompt={"id": prompt_v1.prompt_id},
        stream=False,
    )
    _assert_echo(response_v1, mock_sentinel, "You are a formal assistant.")

    prompt_v2 = client.prompts.update(
        prompt_v1.prompt_id,
        version=1,
        prompt="You are a casual, friendly assistant. Always begin your response with 'Casual response:' and a conversational tone.",
        variables=[],
    )
    assert prompt_v2.version == 2
    assert prompt_v2.prompt_id == prompt_v1.prompt_id

    # Default version (now v2)
    response_v2_default = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Tell me about Python."}],
        prompt={"id": prompt_v1.prompt_id},
        stream=False,
    )
    _assert_echo(response_v2_default, mock_sentinel, "You are a casual, friendly assistant.")

    # Explicitly v1
    response_v1_explicit = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Tell me about Python."}],
        prompt={"id": prompt_v1.prompt_id, "version": "1"},
        stream=False,
    )
    _assert_echo(response_v1_explicit, mock_sentinel, "You are a formal assistant.")


def test_prompt_template_with_streaming(responses_client_with_prompts, text_model_id, mock_sentinel):
    """The expanded system message reaches the provider on streaming requests too."""
    client = responses_client_with_prompts

    prompt = client.prompts.create(prompt="You are a {{ role }} assistant.", variables=["role"])

    response = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Hello"}],
        prompt={"id": prompt.prompt_id, "variables": {"role": text_var("friendly")}},
        stream=True,
    )

    events = []
    for chunk in response:
        events.append(chunk)
        if chunk.type == "response.created":
            assert chunk.response.status == "in_progress"
            assert chunk.response.prompt.id == prompt.prompt_id
        elif chunk.type == "response.completed":
            assert chunk.response.status == "completed"
            assert chunk.response.prompt.id == prompt.prompt_id

    event_types = {e.type for e in events}
    assert "response.created" in event_types
    assert "response.completed" in event_types

    assert "role" in events[-1].response.prompt.variables.keys()
    assert mock_sentinel in events[-1].response.output_text
    assert "You are a friendly assistant." in events[-1].response.output_text
    assert "{{" not in events[-1].response.output_text


def test_prompt_template_with_multi_turn(responses_client_with_prompts, text_model_id, mock_sentinel):
    """Prompt is request-scoped, per OpenAI's documented semantics for
    request-level guidance: it applies to the request that supplies it, and a
    continuation via previous_response_id does not re-apply it unless the
    prompt is passed again."""
    client = responses_client_with_prompts

    prompt = client.prompts.create(prompt="You are a {{ specialty }} tutor.", variables=["specialty"])

    # First turn: the prompt is expanded into the system message on the wire.
    response = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "What is your specialty?"}],
        prompt={"id": prompt.prompt_id, "variables": {"specialty": text_var("mathematics")}},
        stream=False,
    )
    _assert_echo(response, mock_sentinel, "You are a mathematics tutor.")

    # Second turn: no prompt supplied, so the provider receives no system
    # message — the reply is the sentinel alone, with no echo of the
    # turn-1 expansion.
    response2 = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Can you help me with algebra?"}],
        previous_response_id=response.id,
        stream=False,
    )
    assert response2.prompt is None
    assert response2.output_text == mock_sentinel

    # Third turn: passing the prompt explicitly re-applies it on the wire.
    response3 = client.responses.create(
        model=text_model_id,
        input=[{"role": "user", "content": "Now solve this for x"}],
        previous_response_id=response2.id,
        prompt={"id": prompt.prompt_id, "variables": {"specialty": text_var("mathematics")}},
        stream=False,
    )
    _assert_echo(response3, mock_sentinel, "You are a mathematics tutor.")


def test_nonexistent_prompt_id(responses_client_with_prompts, text_model_id):
    """A response fails when the prompt does not exist."""
    client = responses_client_with_prompts

    with pytest.raises(Exception) as e:
        client.responses.create(
            model=text_model_id,
            input=[{"role": "user", "content": "Hello"}],
            prompt={"id": "pmpt_nonexistent_12345"},
            stream=False,
        )

    assert e.value.status_code == 404
    assert "not found" in str(e.value).lower()


def test_invalid_prompt_version(responses_client_with_prompts, text_model_id):
    """A response fails when the prompt version does not exist."""
    client = responses_client_with_prompts

    prompt = client.prompts.create(prompt="You are helpful.", variables=[])

    with pytest.raises(Exception) as e:
        client.responses.create(
            model=text_model_id,
            input=[{"role": "user", "content": "Hello"}],
            prompt={"id": prompt.prompt_id, "version": "99"},
            stream=False,
        )

    assert e.value.status_code == 404
    assert "not found" in str(e.value).lower()
