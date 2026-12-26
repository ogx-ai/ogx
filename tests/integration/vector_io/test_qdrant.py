# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import time
from io import BytesIO

import pytest

# Manual replay run:
#   docker run -d --rm --name ogx-qdrant-test \
#     -p 127.0.0.1:6333:6333 qdrant/qdrant
#   cp src/ogx/distributions/ci-tests/config.yaml /tmp/ogx-ci-tests.yaml
# Edit /tmp/ogx-ci-tests.yaml's server section to add `insecure: true` and
# `host: 127.0.0.1`, then run:
#   QDRANT_API_KEY= OGX_PORT=18321 uv run pytest \
#     tests/integration/vector_io/test_qdrant.py \
#     --stack-config=server:/tmp/ogx-ci-tests.yaml \
#     --setup=mock --embedding-dimension=1536 --inference-mode=replay
# Stop the container with `docker stop ogx-qdrant-test`.
# The dedicated Vector IO integration workflow starts Qdrant and exercises this
# test with the remote::qdrant matrix lane.


@pytest.fixture
def compat_client_with_empty_stores(compat_client):
    def clear_resources():
        try:
            for vector_store in compat_client.vector_stores.list().data:
                compat_client.vector_stores.delete(vector_store_id=vector_store.id)
        except Exception:
            pass
        try:
            for file in compat_client.files.list().data:
                compat_client.files.delete(file_id=file.id)
        except Exception:
            pass

    clear_resources()
    yield compat_client
    clear_resources()


def test_qdrant_concurrent_file_attachments(
    compat_client_with_empty_stores,
    client_with_models,
    embedding_model_id,
    embedding_dimension,
):
    """Attach multiple files concurrently to the same remote Qdrant collection."""
    provider = next(
        (
            provider
            for provider in client_with_models.providers.list()
            if provider.api == "vector_io" and provider.provider_id == "qdrant"
        ),
        None,
    )
    if provider is None:
        pytest.skip("This integration test requires the remote Qdrant provider")

    client = compat_client_with_empty_stores
    vector_store = client.vector_stores.create(
        name="qdrant_concurrent_attachments",
        extra_body={
            "embedding_model": embedding_model_id,
            "embedding_dimension": int(embedding_dimension),
            "provider_id": provider.provider_id,
        },
    )

    file_ids = []
    for index in range(2):
        with BytesIO(f"Concurrent Qdrant attachment test document {index}.".encode()) as file_buffer:
            file_buffer.name = f"qdrant_concurrent_{index}.txt"
            file = client.files.create(file=file_buffer, purpose="assistants")
        file_ids.append(file.id)

    batch = client.vector_stores.file_batches.create(
        vector_store_id=vector_store.id,
        file_ids=file_ids,
    )

    for _ in range(60):
        batch = client.vector_stores.file_batches.retrieve(
            vector_store_id=vector_store.id,
            batch_id=batch.id,
        )
        if batch.status in {"completed", "failed", "cancelled"}:
            break
        time.sleep(1)

    assert batch.status == "completed", f"Qdrant file batch ended with status {batch.status}"
    assert batch.file_counts.completed == len(file_ids)
    attached_files = client.vector_stores.file_batches.list_files(
        vector_store_id=vector_store.id,
        batch_id=batch.id,
    )
    assert {file.id for file in attached_files.data} == set(file_ids)
    assert all(file.status == "completed" for file in attached_files.data)
