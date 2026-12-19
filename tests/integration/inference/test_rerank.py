# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
import concurrent.futures

import pytest
from ogx_client import BadRequestError as OGXBadRequestError
from ogx_client.models import (
    URL,
    ImageContentItem,
    RerankResponse,
    TextContentItem,
    URLOrData,
)

from tests.integration.fixtures.thinking_off import is_library_client

# Test data
DUMMY_STRING = "string_1"
DUMMY_STRING2 = "string_2"
DUMMY_TEXT = TextContentItem(text=DUMMY_STRING, type="text")
DUMMY_TEXT2 = TextContentItem(text=DUMMY_STRING2, type="text")
DUMMY_IMAGE_URL = ImageContentItem(image=URLOrData(url=URL(uri="https://example.com/image.jpg")), type="image")
DUMMY_IMAGE_BASE64 = ImageContentItem(image=URLOrData(data="base64string"), type="image")

PROVIDERS_SUPPORTING_MEDIA = {}  # Providers that support media input for rerank models


def provider_from_model(client_with_models, model_id):
    models = {m.id: m for m in client_with_models.models.list().data}
    models.update(
        {
            m.custom_metadata["provider_resource_id"]: m
            for m in client_with_models.models.list().data
            if m.custom_metadata and "provider_resource_id" in m.custom_metadata
        }
    )
    provider_id = models[model_id].custom_metadata["provider_id"]
    providers = {p.provider_id: p for p in client_with_models.providers.list()}
    return providers[provider_id]


def skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id):
    provider = provider_from_model(client_with_models, rerank_model_id)
    supported_providers = {
        "inline::sentence-transformers",
        "remote::llama-cpp-server",
        "remote::nvidia",
        "remote::vllm",
    }
    if provider.provider_type not in supported_providers:
        pytest.skip(f"{provider.provider_type} doesn't support rerank models")


def _validate_rerank_response(response: RerankResponse, items: list) -> None:
    """
    Validate that a rerank response has the correct structure and ordering.

    Args:
        response: The RerankResponse to validate
        items: The original items list that was ranked

    Raises:
        AssertionError: If any validation fails
    """
    seen = set()
    last_score = float("inf")
    for d in response:
        assert 0 <= d.index < len(items), f"Index {d.index} out of bounds for {len(items)} items"
        assert d.index not in seen, f"Duplicate index {d.index} found"
        seen.add(d.index)
        assert isinstance(d.relevance_score, float), f"Score must be float, got {type(d.relevance_score)}"
        assert d.relevance_score <= last_score, f"Scores not in descending order: {d.relevance_score} > {last_score}"
        last_score = d.relevance_score


def _validate_semantic_ranking(response: RerankResponse, items: list, expected_first_item: str) -> None:
    """
    Validate that the expected most relevant item ranks first.

    Args:
        response: The RerankResponse to validate
        items: The original items list that was ranked
        expected_first_item: The expected first item in the ranking

    Raises:
        AssertionError: If any validation fails
    """
    if not response:
        raise AssertionError("No ranking data returned in response")

    actual_first_index = response[0].index
    actual_first_item = items[actual_first_index]
    assert actual_first_item == expected_first_item, (
        f"Expected '{expected_first_item}' to rank first, but '{actual_first_item}' ranked first instead."
    )


@pytest.mark.parametrize(
    "query,items",
    [
        (DUMMY_STRING, [DUMMY_STRING, DUMMY_STRING2]),
        (DUMMY_TEXT, [DUMMY_TEXT, DUMMY_TEXT2]),
        (DUMMY_STRING, [DUMMY_STRING2, DUMMY_TEXT]),
        (DUMMY_TEXT, [DUMMY_STRING, DUMMY_TEXT2]),
    ],
    ids=[
        "string-query-string-items",
        "text-query-text-items",
        "mixed-content-1",
        "mixed-content-2",
    ],
)
def test_rerank_text(client_with_models, rerank_model_id, query, items):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)

    response = client_with_models.alpha.inference.rerank(model=rerank_model_id, query=query, items=items)
    assert hasattr(response, "__len__") and callable(response.__len__), (
        f"Expected a list-like response, got {type(response)}"
    )
    assert len(response) <= len(items)
    _validate_rerank_response(response, items)


def test_rerank_text_parallel(client_with_models, rerank_model_id):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)
    query_items = [
        (DUMMY_STRING, [DUMMY_STRING, DUMMY_STRING2]),
        (DUMMY_TEXT, [DUMMY_TEXT, DUMMY_TEXT2]),
        (DUMMY_STRING, [DUMMY_STRING2, DUMMY_TEXT]),
        (DUMMY_TEXT, [DUMMY_STRING, DUMMY_TEXT2]),
    ]
    future_to_items = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(query_items)) as executor:
        for query, items in query_items:
            future = executor.submit(
                client_with_models.alpha.inference.rerank, model=rerank_model_id, query=query, items=items
            )
            future_to_items[future] = items

        for future in concurrent.futures.as_completed(future_to_items):
            original_items = future_to_items[future]

            # .result() will raise the 500 Error as RuntimeError here if the Rust borrower bug is present
            response = future.result()

            assert len(response) >= 0, f"Expected a list-like response, got {type(response)}"
            assert len(response) <= len(original_items)
            _validate_rerank_response(response, original_items)


@pytest.mark.parametrize(
    "query,items",
    [
        (DUMMY_IMAGE_URL, [DUMMY_STRING]),
        (DUMMY_IMAGE_BASE64, [DUMMY_TEXT]),
        (DUMMY_TEXT, [DUMMY_IMAGE_URL]),
        (DUMMY_IMAGE_BASE64, [DUMMY_IMAGE_URL, DUMMY_STRING, DUMMY_IMAGE_BASE64, DUMMY_TEXT]),
        (DUMMY_TEXT, [DUMMY_IMAGE_URL, DUMMY_STRING, DUMMY_IMAGE_BASE64, DUMMY_TEXT]),
    ],
    ids=[
        "image-query-url",
        "image-query-base64",
        "text-query-image-item",
        "mixed-content-1",
        "mixed-content-2",
    ],
)
def test_rerank_image(client_with_models, rerank_model_id, query, items):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)

    if rerank_model_id not in PROVIDERS_SUPPORTING_MEDIA:
        error_type = ValueError if is_library_client(client_with_models) else OGXBadRequestError
        with pytest.raises(error_type):
            client_with_models.alpha.inference.rerank(model=rerank_model_id, query=query, items=items)
    else:
        response = client_with_models.alpha.inference.rerank(model=rerank_model_id, query=query, items=items)

        assert len(response) >= 0, f"Expected a list-like response, got {type(response)}"
        assert len(response) <= len(items)
        _validate_rerank_response(response, items)


def test_rerank_max_results(client_with_models, rerank_model_id):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)

    items = [DUMMY_STRING, DUMMY_STRING2, DUMMY_TEXT, DUMMY_TEXT2]
    max_num_results = 2

    response = client_with_models.alpha.inference.rerank(
        model=rerank_model_id,
        query=DUMMY_STRING,
        items=items,
        max_num_results=max_num_results,
    )

    assert len(response) >= 0, f"Expected a list-like response, got {type(response)}"
    assert len(response) == max_num_results
    _validate_rerank_response(response, items)


def test_rerank_max_results_larger_than_items(client_with_models, rerank_model_id):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)

    items = [DUMMY_STRING, DUMMY_STRING2]
    response = client_with_models.alpha.inference.rerank(
        model=rerank_model_id,
        query=DUMMY_STRING,
        items=items,
        max_num_results=10,  # Larger than items length
    )

    assert len(response) >= 0, f"Expected a list-like response, got {type(response)}"
    assert len(response) <= len(items)  # Should return at most len(items)


@pytest.mark.parametrize(
    "query,items,expected_first_item",
    [
        (
            "What is a reranking model? ",
            [
                "A reranking model reranks a list of items based on the query. ",
                "Machine learning algorithms learn patterns from data. ",
                "Python is a programming language. ",
            ],
            "A reranking model reranks a list of items based on the query. ",
        ),
        (
            "What is C++?",
            [
                "Learning new things is interesting. ",
                "C++ is a programming language. ",
                "Books provide knowledge and entertainment. ",
            ],
            "C++ is a programming language. ",
        ),
        (
            "What are good learning habits? ",
            [
                "Cooking pasta is a fun activity. ",
                "Plants need water and sunlight. ",
                "Good learning habits include reading daily and taking notes. ",
            ],
            "Good learning habits include reading daily and taking notes. ",
        ),
    ],
)
def test_rerank_semantic_correctness(client_with_models, rerank_model_id, query, items, expected_first_item):
    skip_if_provider_doesnt_support_rerank(client_with_models, rerank_model_id)

    response = client_with_models.alpha.inference.rerank(model=rerank_model_id, query=query, items=items)

    _validate_rerank_response(response, items)
    _validate_semantic_ranking(response, items, expected_first_item)


def test_skip_if_provider_doesnt_support_rerank():
    from unittest.mock import MagicMock

    mock_model = MagicMock()
    mock_model.id = "test-rerank-model"
    mock_model.custom_metadata = {"provider_id": "test-provider-id"}

    mock_client = MagicMock()
    mock_client.models.list.return_value.data = [mock_model]

    # Verify canonical sentence-transformers, remote::llama-cpp-server, remote::nvidia, and remote::vllm are supported
    for supported_provider in (
        "inline::sentence-transformers",
        "remote::llama-cpp-server",
        "remote::nvidia",
        "remote::vllm",
    ):
        mock_provider = MagicMock()
        mock_provider.provider_id = "test-provider-id"
        mock_provider.provider_type = supported_provider
        mock_client.providers.list.return_value = [mock_provider]

        # Should not raise pytest.skip
        skip_if_provider_doesnt_support_rerank(mock_client, "test-rerank-model")

    # Verify unsupported providers are skipped
    for unsupported_provider in ("remote::together", "remote::fireworks", "remote::openai"):
        mock_provider = MagicMock()
        mock_provider.provider_id = "test-provider-id"
        mock_provider.provider_type = unsupported_provider
        mock_client.providers.list.return_value = [mock_provider]

        with pytest.raises(pytest.skip.Exception):
            skip_if_provider_doesnt_support_rerank(mock_client, "test-rerank-model")
