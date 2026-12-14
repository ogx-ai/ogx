# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import time

import pytest
from langchain_openai import ChatOpenAI

from ..helpers import (
    assert_text_contains,
    blanket_reasoning_effort,
    is_weak_model,
    normalize_text,
    provider_from_model,
)

__all__ = [
    "assert_text_contains",
    "is_weak_model",
    "normalize_text",
    "new_vector_store",
    "provider_from_model",
    "skip_if_provider_is_vertexai",
    "skip_if_text_model_prefix",
    "upload_file",
    "wait_for_file_attachment",
    "extract_text_content",
    "langchain_chat",
]


def skip_if_provider_is_vertexai(client_with_models, model_id, reason=""):
    provider = provider_from_model(client_with_models, model_id)
    if provider.provider_type == "remote::vertexai":
        msg = f"Model {model_id} hosted by {provider.provider_type}"
        if reason:
            msg += f": {reason}"
        pytest.skip(msg)


def is_gpt_5_nano(model_id: str | None) -> bool:
    """Whether the model is in the gpt-5 nano tier (gpt-5-nano, gpt-5.4-nano, ...)."""
    base = model_id.rsplit("/", 1)[-1] if model_id else ""
    return base.startswith("gpt-5") and base.endswith("-nano")


# The gpt-5 nano tier rejects the logprobs and top_p parameters in chat
# completions ("You are not allowed to request logprobs from this model" /
# "Unsupported parameter: 'top_p'"), so tests exercising those parameters
# skip for it.
def skip_if_gpt_nano_limited_params(model_id, param):
    if is_gpt_5_nano(model_id):
        pytest.skip(f"Model {model_id} does not support {param}.")


def skip_if_text_model_prefix(request, prefix, reason):
    """Skip the test when the text model ID starts with the given provider prefix.

    Intended for module-level autouse fixtures that exclude a whole file for
    models that cannot reliably run a category of tests (e.g. WatsonX and
    Bedrock GPT-OSS tool calling).
    """
    if "text_model_id" in request.fixturenames:
        text_model_id = request.getfixturevalue("text_model_id")
        if text_model_id and text_model_id.startswith(prefix):
            pytest.skip(reason)


def new_vector_store(openai_client, name, embedding_model, embedding_dimension):
    """Create a new vector store, cleaning up any existing one with the same name."""
    # Ensure we don't reuse an existing vector store
    vector_stores = openai_client.vector_stores.list()
    for vector_store in vector_stores:
        if vector_store.name == name:
            openai_client.vector_stores.delete(vector_store_id=vector_store.id)

    # Create a new vector store

    vector_store = openai_client.vector_stores.create(
        name=name,
        extra_body={"embedding_model": embedding_model, "embedding_dimension": embedding_dimension},
    )
    return vector_store


def upload_file(openai_client, name, file_path):
    """Upload a file, cleaning up any existing file with the same name."""
    # Ensure we don't reuse an existing file
    files = openai_client.files.list()
    for file in files:
        if file.filename == name:
            openai_client.files.delete(file_id=file.id)

    # Upload a text file with our document content
    return openai_client.files.create(file=open(file_path, "rb"), purpose="assistants")


def wait_for_file_attachment(compat_client, vector_store_id, file_id):
    """Wait for a file to be attached to a vector store."""
    file_attach_response = compat_client.vector_stores.files.retrieve(
        vector_store_id=vector_store_id,
        file_id=file_id,
    )

    while file_attach_response.status == "in_progress":
        time.sleep(0.1)
        file_attach_response = compat_client.vector_stores.files.retrieve(
            vector_store_id=vector_store_id,
            file_id=file_id,
        )

    assert file_attach_response.status == "completed", f"Expected file to be attached, got {file_attach_response}"
    assert not file_attach_response.last_error
    return file_attach_response


def extract_text_content(content: str | list[str] | list[dict]):
    """
    Extract text from response.content which can be:
    - str: return as-is
    - list of dicts with 'text' key: extract and join text
    - list of str: join strings
    """
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                texts.append(item["text"])
            elif isinstance(item, str):
                texts.append(item)
        return "".join(texts)
    else:
        return str(content)


def langchain_chat(responses_client, text_model_id, use_previous_response_id: bool | None = False):
    """Return a langchain chat instance"""
    from ogx.testing.api_recorder import build_test_id_async_http_client, build_test_id_http_client

    base_url = str(responses_client.base_url)
    url = base_url if base_url.endswith("/v1/") else base_url + "/v1/"

    api_key = responses_client.api_key or "fake"

    # Suite blanket: thinking off for non-reasoning tests (fixtures/thinking_off.py).
    # None means the model's wires reject every blanket value (gpt-5 family);
    # send no reasoning parameter at all in that case.
    effort = blanket_reasoning_effort(text_model_id)
    extra_body = {"reasoning": {"effort": effort}} if effort is not None else None

    return ChatOpenAI(
        base_url=url,
        api_key=api_key,
        model=text_model_id,
        use_responses_api=True,
        use_previous_response_id=use_previous_response_id,
        extra_body=extra_body,
        # ChatOpenAI constructs its own OpenAI/AsyncOpenAI clients internally (.invoke() uses
        # the sync one; LangGraph and .ainvoke()/.astream() callers use the async one), so
        # __test_id needs to reach both. This was previously the one gap the old
        # _prepare_request patch never covered, since it only ever patched openai.OpenAI (#6627).
        http_client=build_test_id_http_client(),
        http_async_client=build_test_id_async_http_client(),
    )
