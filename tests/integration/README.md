# Integration Testing Guide

Integration tests verify complete workflows across different providers using OGX's record-replay system.

For the list of target models per provider and their CI lanes, see [TARGET_MODELS.md](TARGET_MODELS.md).

## Quick Start

```bash
# Run all integration tests with existing recordings
uv run --group dev \
  pytest -sv tests/integration/ --stack-config=starter
```

### Provider dependencies

`scripts/integration-tests.sh` checks that the provider dependencies for the
stack config are installed — the same `ogx stack list-deps <config> |
xargs -L1 uv pip install` step CI runs — and fails early with the exact
install command when any are missing. Pass `--install-deps` to install them
automatically before running the tests.

## Configuration Options

You can see all options with:

```bash
cd tests/integration

# this will show a long list of options, look for "Custom options:"
pytest --help
```

Here are the most important options:

- `--stack-config`: specify the stack config to use. You have four ways to point to a stack:
  - **`server:<config>`** - automatically start a server with the given config (e.g., `server:starter`). This provides one-step testing by auto-starting the server if the port is available, or reusing an existing server if already running.
  - **`server:<config>:<port>`** - same as above but with a custom port (e.g., `server:starter:8322`)
  - a URL which points to a OGX distribution server
  - a distribution name (e.g., `starter`) or a path to a `config.yaml` file
  - a comma-separated list of api=provider pairs, e.g. `inference=ollama,responses=builtin`. This is most useful for testing a single API surface.
- `--env`: set environment variables, e.g. --env KEY=value. this is a utility option to set environment variables required by various providers.

Model parameters can be influenced by the following options:

- `--text-model`: comma-separated list of text models.
- `--vision-model`: comma-separated list of vision models.
- `--embedding-model`: comma-separated list of embedding models.
- `--judge-model`: comma-separated list of judge models.
- `--rerank-model`: comma-separated list of rerank models.
- `--embedding-dimension`: output dimensionality of the embedding model to use for testing. Default: 768

Each of these are comma-separated lists and can be used to generate multiple parameter combinations. Note that tests will be skipped
if no model is specified.

### Suites and Setups

- `--suite`: single named suite that narrows which tests are collected.
- Available suites:
  - `base`: collects most tests (excludes responses)
  - `responses`: collects tests under `tests/integration/responses` (needs strong tool-calling models)
  - `prompts`: collects tests under `tests/integration/prompts` (prompt template expansion against the mock echo backend; runs live on the `mock` setup, no recordings)
  - `file_search`: collects tests under `tests/integration/file_search` (file search mechanics against the mock backend, which drives the tool loop deterministically; runs live on the `mock` setup, no recordings)
  - `vision`: collects only `tests/integration/inference/test_vision_inference.py`
  - `auth`: kubernetes-auth access-control tests. Its `auth` setup is `matrix_excluded`, so this suite only ever runs under the dedicated auth workflow (which stands up the k8s auth provider) and never in the standard CI matrix
  - `connect-cli`: drives the real agent CLIs (Claude Code, Codex, OpenCode) through `ogx connect <agent>` against the mock setup. The tests self-skip unless the CLIs are installed, so they only actually run under the dedicated connect-cli workflow
- `--setup`: global configuration that can be used with any suite. Setups prefill model/env defaults; explicit CLI flags always win.
  - Available setups:
    - `ollama`: Local Ollama provider with lightweight models (sets OLLAMA_URL, uses qwen3.5:0.8b)
    - `vllm`: vLLM provider running natively on the host (sets VLLM_URL, uses Qwen/Qwen3.5-0.8B)
    - `gpt`: OpenAI GPT models for high-quality responses (uses gpt-4o)
    - `claude`: Anthropic Claude models for high-quality responses (uses claude-3-5-sonnet)

Examples

```bash
# Run conversations tests with GPT for high-quality responses
pytest -s -v tests/integration/conversations --stack-config=server:starter --setup=gpt

# Fast responses run with a strong tool-calling model
pytest -s -v tests/integration --stack-config=server:starter --suite=responses --setup=gpt

# Fast single-file vision run with Ollama defaults
pytest -s -v tests/integration --stack-config=server:starter --suite=vision --setup=ollama

# Base suite with VLLM for performance
pytest -s -v tests/integration --stack-config=server:starter --suite=base --setup=vllm

# Override a default from setup
pytest -s -v tests/integration --stack-config=server:starter \
  --suite=responses --setup=gpt --embedding-model=text-embedding-3-small
```

## Examples

### Testing against a Server

Run all inference tests by auto-starting a server with the `starter` config:

```bash
OLLAMA_URL=http://localhost:11434 \
  pytest -s -v tests/integration/inference \
   --stack-config=server:starter \
   --text-model=ollama/qwen3.5:0.8b \
   --embedding-model=nomic-embed-text-v1.5
```

Run tests with auto-server startup on a custom port:

```bash
OLLAMA_URL=http://localhost:11434 \
  pytest -s -v tests/integration/inference/ \
   --stack-config=server:starter:8322 \
   --text-model=ollama/qwen3.5:0.8b \
   --embedding-model=nomic-embed-text-v1.5
```

### Testing with Library Client

The library client constructs the Stack "in-process" instead of using a server. This is useful during the iterative development process since you don't need to constantly start and stop servers.

You can do this by simply using `--stack-config=starter` instead of `--stack-config=server:starter`.

### Using ad-hoc distributions

Sometimes, you may want to make up a distribution on the fly. This is useful for testing a single provider or a single API or a small combination of providers. You can do so by specifying a comma-separated list of api=provider pairs to the `--stack-config` option, e.g. `inference=remote::ollama,responses=inline::builtin`.

```bash
pytest -s -v tests/integration/inference/ \
   --stack-config=inference=remote::ollama,responses=inline::builtin \
   --text-model=$TEXT_MODELS \
   --vision-model=$VISION_MODELS \
   --embedding-model=$EMBEDDING_MODELS
```

Another example: Running Vector IO tests for embedding models:

```bash
pytest -s -v tests/integration/vector_io/ \
   --stack-config=inference=inline::sentence-transformers,vector_io=inline::sqlite-vec \
   --embedding-model=nomic-embed-text-v1.5
```

## Recording Modes

The testing system supports four modes controlled by environment variables:

### REPLAY Mode (Default)

Uses cached responses instead of making API calls:

```bash
pytest tests/integration/
```

### RECORD-IF-MISSING Mode (Recommended for adding new tests)

Records only when no recording exists, otherwise replays. This is the preferred mode for iterative development:

```bash
pytest tests/integration/inference/test_new_feature.py --inference-mode=record-if-missing
```

### RECORD Mode

**Force-records all API interactions**, overwriting existing recordings. Use with caution as this will re-record everything:

```bash
pytest tests/integration/inference/test_new_feature.py --inference-mode=record
```

### LIVE Mode

Tests make real API calls (not recorded):

```bash
pytest tests/integration/ --inference-mode=live
```

By default, the recording directory is `tests/integration/recordings`. You can override this by setting the `OGX_TEST_RECORDING_DIR` environment variable.

## Managing Recordings

### SGLang Recordings

SGLang uses Qwen3.5-0.8B for the `sglang` setup and
`togethercomputer/Tev1-0.8B-experimental` for `sglang-systemone`. Live recording
uses the AMX backend of the pinned SGLang CPU image. An AVX-512-only
runner can pass import but hit an illegal instruction in Qwen3 Q/K norm; Tev1
also needs the AMX gated RMSNorm path. Automatic PR recording skips unsupported
runners and
reports the skip in the job summary; manually dispatched recording fails with a
message to re-run that job. No recordings are produced in either case. Re-run the
job to request another runner. Replay uses the saved responses and does not
require AMX or a running SGLang server.

### vLLM SystemOne Recordings

The `vllm` setup uses Qwen/Qwen3.5-0.8B, and `vllm-systemone` uses
`togethercomputer/Tev1-0.8B-experimental`, served natively (no container) by
the pinned vLLM 0.34.0 CPU wheel against vLLM's structured decisions API
(`/v1/systemone`). Both checkpoints are pinned to immutable HuggingFace
commits, and every file is sha256-verified before use. Replay uses the saved
responses and does not require a running vLLM server.

### Model-List Recordings

`models-*.json` files record provider model-list responses
(`models-{request_hash}-{model_set_digest}.json`). Replay unions the bodies of
every digest for a request hash, so stale model catalogs accumulate one digest
per recording. `scripts/cleanup_recordings.py` prunes them:

- files whose filename hash no longer matches the current hash function are
  unreachable by any replay lookup, and
- model-set digests that add no model referenced by the test suites (recording
  requests + CI stack-config registrations) are redundant, with the
  guarantee that the kept files per (directory, request hash) still cover
  every referenced model and that each group keeps at least one file.

### Viewing Recordings

```bash
# See what's recorded
sqlite3 recordings/index.sqlite "SELECT endpoint, model, timestamp FROM recordings;"

# Inspect specific response
cat recordings/responses/abc123.json | jq '.'
```

### Re-recording Tests

#### Automatic Re-recording on Replay Failure (Recommended)

When a replay run fails because a test recording is missing (e.g. a PR with
new or modified tests), the triage workflow
(`record-missing-on-replay-failure.yml`) automatically:

1. Parses the failed jobs' logs for "Recording not found" misses
2. Dispatches a record run narrowed to exactly the affected lanes and tests
   (secret-free ollama-based lanes, no API keys needed)
3. Commits the recordings back to your PR

The record workflow uses two steps for security:

- Step 1: Runs tests with read-only permissions and uploads recordings as artifacts
- Step 2: Commits recordings from artifacts (only runs trusted base repo code with write permissions)

**For PR authors:**

- Nothing to do — PRs with new or modified tests get recorded automatically
- Works for both same-repo and fork PRs (if "Allow edits from maintainers" is enabled)
- Recording commits trigger the replay tests again to validate the recordings work

**For maintainers** - recording with providers requiring API keys (gpt, azure, bedrock):

Via GitHub UI:

1. Go to **Actions** → **Integration Tests (Record)**
2. Click **Run workflow**
3. Enter PR number and providers: `gpt,azure`

Via GitHub CLI:

```bash
# Record for a specific PR with multiple providers
gh workflow run record-integration-tests.yml \
  -f pr_number=1234 \
  -f providers="gpt,azure"

# Just gpt
gh workflow run record-integration-tests.yml \
  -f pr_number=1234 \
  -f providers="gpt"

# Record specific subdirectories or patterns
gh workflow run record-integration-tests.yml \
  -f pr_number=1234 \
  -f subdirs="agents,inference"

gh workflow run record-integration-tests.yml \
  -f pr_number=1234 \
  -f pattern="test_streaming"
```

**Forcing a full re-record:** Recordings are keyed by the SHA256 of the request body, so `record-if-missing` never overwrites existing recordings. This matters when a pinned test server is bumped, since recordings captured against the old server stay stale for as long as the request body is unchanged. To force a full re-record, dispatch with `inference_mode=record`:

```bash
gh workflow run record-integration-tests.yml \
  -f pr_number=1234 -f providers="vllm" -f inference_mode=record
```

Note that `record` overwrites all existing recordings for the selected provider/suite, producing a large recording diff on the PR branch. This option is only available via manual `workflow_dispatch`; the replay-failure triage always dispatches `record-if-missing`.

**Available providers:**

- `ollama` - No API keys (secret-free; triage-dispatchable)
- `llama-cpp-server` - No API keys (secret-free; triage-dispatchable)
- `vllm` - No API keys (secret-free; triage-dispatchable; installed natively from a pinned CPU wheel)
- `text-embeddings-inference` - No API keys (secret-free; triage-dispatchable)
- `gpt` - OpenAI (requires `OPENAI_API_KEY` secret)
- `azure` - Azure OpenAI (requires `AZURE_API_KEY`, `AZURE_API_BASE` secrets)
- `bedrock` - AWS Bedrock (requires `AWS_BEARER_TOKEN_BEDROCK` secret)
- `watsonx` - IBM watsonx (requires `WATSONX_API_KEY`, `WATSONX_BASE_URL`, `WATSONX_PROJECT_ID` secrets)

**Adding new providers:**

1. Add a new entry to the `provider` matrix in `.github/workflows/record-integration-tests.yml`:

   ```yaml
   - setup: your-provider
     suite: responses
   ```

2. Add the provider's API key env var in the `Run and record tests` step:

   ```yaml
   YOUR_PROVIDER_API_KEY: ${{ matrix.provider.setup == 'your-provider' && secrets.YOUR_PROVIDER_API_KEY || '' }}
   ```

3. Add the GitHub secret in repo settings

#### Local Re-recording

```bash
# Re-record specific tests
pytest -s -v --stack-config=server:starter tests/integration/inference/test_modified.py --inference-mode=record
```

Note that when re-recording tests, you must use a Stack pointing to a server (i.e., `server:starter`). This subtlety exists because the set of tests run in server are a superset of the set of tests run in the library client.

## Writing Tests

### Basic Test Pattern

```python
def test_basic_chat_completion(ogx_client, text_model_id):
    response = ogx_client.chat.completions.create(
        model=text_model_id,
        messages=[{"role": "user", "content": "Hello"}],
    )

    # Test structure, not AI output quality
    assert response.choices[0].message is not None
    assert isinstance(response.choices[0].message.content, str)
    assert len(response.choices[0].message.content) > 0
```

### Provider-Specific Tests

```python
def test_asymmetric_embeddings(ogx_client, embedding_model_id):
    if embedding_model_id not in MODELS_SUPPORTING_TASK_TYPE:
        pytest.skip(f"Model {embedding_model_id} doesn't support task types")

    query_response = ogx_client.inference.embeddings(
        model_id=embedding_model_id,
        contents=["What is machine learning?"],
        task_type="query",
    )

    assert query_response.embeddings is not None
```

## TypeScript Client Replays

TypeScript SDK tests can run alongside Python tests when testing against `server:<config>` stacks. Set `TS_CLIENT_PATH` to the path or version of `ogx-client-typescript` to enable:

```bash
# Use the latest published npm package (responses suite)
TS_CLIENT_PATH=latest scripts/integration-tests.sh --stack-config server:ci-tests --suite responses --setup gpt

# Use local checkout from ~/.cache (recommended for development)
git clone https://github.com/ogx-ai/ogx-client-typescript.git ~/.cache/ogx-client-typescript
TS_CLIENT_PATH=~/.cache/ogx-client-typescript scripts/integration-tests.sh --stack-config server:ci-tests --suite responses --setup gpt

# Run base suite with TypeScript tests
TS_CLIENT_PATH=~/.cache/ogx-client-typescript scripts/integration-tests.sh --stack-config server:ci-tests --suite base --setup ollama
```

TypeScript tests run immediately after Python tests pass, using the same replay fixtures. The mapping between Python suites/setups and TypeScript test files is defined in `tests/integration/client-typescript/suites.json`.

If `TS_CLIENT_PATH` is unset, TypeScript tests are skipped entirely. `--typescript-only` (skip the Python tests) fails instead when `TS_CLIENT_PATH` is unset or the stack config is not a server, since it would otherwise run no tests at all.

### Recording TypeScript client requests

The TypeScript client serializes request bodies with a different byte layout than the Python client, so its requests hash to their own recordings: a Python recording never satisfies a TypeScript replay, and vice versa. Anything that changes recorded request bodies (a model migration, a client serialization change, a new test in `client-typescript/__tests__/`) needs TypeScript-side recordings as well.

The Integration Tests (Record) workflow records them: lanes whose suite and setup have TypeScript tests mapped in `suites.json` also run the TypeScript suite against the recording server, checked out from `ogx-client-typescript` `main`, so `record-if-missing` fills in both clients' recordings. The workflow runs automatically on PRs for the ollama lanes; dispatch it for other lanes (e.g. `gpt` / `responses`), or after a change in `ogx-client-typescript` itself, which does not trigger it.

To record locally instead, run only the TypeScript suite against a live backend:

```bash
TS_CLIENT_PATH=~/.cache/ogx-client-typescript scripts/integration-tests.sh \
  --stack-config server:ci-tests --suite base --setup ollama \
  --inference-mode record-if-missing --typescript-only
```

## Directory Structure

```text
integration/
  admin/               # Admin API tests
  agents/              # Agent orchestration tests
  batches/             # Batch processing tests
  client-typescript/   # TypeScript SDK replay tests
  common/              # Shared test utilities and recording storage
  conversations/       # Conversation persistence tests
  datasets/            # Dataset management tests
  eval/                # Evaluation tests
  files/               # File management tests
  fixtures/            # Test fixtures and data
  inference/           # Inference API tests (chat completion, embeddings, vision)
  inspect/             # Inspect API tests
  post_training/       # Post-training tests
  providers/           # Provider-specific tests
  recordings/          # Cached API responses for replay mode
  responses/           # OpenAI Responses API tests
  scoring/             # Scoring tests
  telemetry/           # Telemetry tests
  test_cases/          # Shared test case definitions
  tools/               # Tool integration tests
  vector_io/           # Vector I/O tests
  conftest.py          # Main conftest (client setup, recording mode, fixtures)
  suites.py            # Suite/setup definitions
  ci_matrix.json       # CI test matrix configuration
```

## Recording System Internals

The record/replay system is implemented in `src/ogx/testing/api_recorder.py`. Key implementation details:

- **Request hashing**: Each API call is matched to a recording by hashing its parameters (method name, model, messages, etc.). This allows replay even when test execution order changes.
- **Deterministic IDs**: During replay, resource IDs (files, vector stores, etc.) are generated deterministically using counters, so tests produce the same IDs across runs.
- **Storage format**: Recordings are stored as JSON files in provider-specific directories. An SQLite index maps request hashes to response files.
- **Streaming**: Streamed responses are recorded as complete sequences of chunks, then replayed chunk-by-chunk to faithfully reproduce streaming behavior.
