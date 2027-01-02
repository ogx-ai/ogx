#!/bin/bash
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

set -euo pipefail

# Integration test runner script for OGX
# This script extracts the integration test logic from GitHub Actions
# to allow developers to run integration tests locally

# Default values
STACK_CONFIG=""
TEST_SUITE="base"
TEST_SETUP=""
TEST_SUBDIRS=""
TEST_FILE=""
TEST_PATTERN=""
INFERENCE_MODE="replay"
TEXT_MODEL=""
VISION_MODEL=""
NON_VISION_MODEL=""
RERANK_MODEL=""
EXTRA_PARAMS=""
COLLECT_ONLY=false
TYPESCRIPT_ONLY=false
INSTALL_DEPS=false
CLIENT_VERSION=""

# Function to display usage
usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Options:
    --stack-config STRING    Stack configuration to use (required)
    --suite STRING           Test suite to run (default: 'base')
    --setup STRING           Test setup (models, env) to use (e.g., 'ollama', 'gpt', 'vllm')
    --text-model STRING      Override text model (e.g. 'ollama/qwen3.5:0.8b', 'openai/gpt-4o')
    --vision-model STRING    Override vision model (e.g. 'ollama/qwen3-vl:2b')
    --non-vision-model STRING    Override non-vision (text-only) model (e.g. 'ollama/phi:latest')
    --rerank-model STRING    Override rerank model (e.g. 'vllm/Qwen/Qwen3-Reranker-0.6B')
    --inference-mode STRING  Inference mode: replay, record-if-missing or record (default: replay)
    --subdirs STRING         Comma-separated list of test subdirectories to run (overrides suite)
    --file PATH              Single test file to run (e.g. tests/integration/responses/test_foo.py)
    --pattern STRING         Regex pattern to pass to pytest -k
    --collect-only           Collect tests only without running them (skips server startup)
    --typescript-only        Skip Python tests and run only TypeScript client tests
    --install-deps           Install missing provider dependencies before running tests
                             (mirrors the CI setup step: ogx stack list-deps <config> | xargs -L1 uv pip install)
    --client-version STRING  Client version to test against (mirrors CI client-version):
                             'latest' generates ogx-client from client-sdks/openapi and installs
                             it over the PyPI pin; 'published' verifies the uv.lock-resolved
                             PyPI version is installed (default: no client management)
    --help                   Show this help message

Suites are defined in tests/integration/suites.py and define which tests to run.
Setups are defined in tests/integration/setups.py and provide global configuration (models, env).

You can also specify subdirectories (of tests/integration) to select tests from, which will override the suite.

Examples:
    # Basic inference tests with ollama (server mode)
    $0 --stack-config server:ci-tests --suite base --setup ollama

    # Basic inference tests with docker
    $0 --stack-config docker:ci-tests --suite base --setup ollama

    # Multiple test directories with vllm
    $0 --stack-config server:ci-tests --subdirs 'inference,agents' --setup vllm

    # Record mode for updating test recordings
    $0 --stack-config server:ci-tests --suite base --inference-mode record

    # Run a single test file
    $0 --stack-config server:ci-tests --file tests/integration/responses/test_responses_access_control.py --setup gpt

    # Override model (setup still provides env, e.g. OLLAMA_URL)
    $0 --stack-config server:ci-tests --suite base --setup ollama --text-model ollama/qwen3.5:0.8b

    # Test against the in-repo generated ogx-client (CI client-version=latest equivalent)
    $0 --stack-config server:ci-tests --suite base --setup gpt --client-version latest
EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
    --stack-config)
        STACK_CONFIG="$2"
        shift 2
        ;;
    --setup)
        TEST_SETUP="$2"
        shift 2
        ;;
    --text-model)
        TEXT_MODEL="$2"
        shift 2
        ;;
    --vision-model)
        VISION_MODEL="$2"
        shift 2
        ;;
    --non-vision-model)
        NON_VISION_MODEL="$2"
        shift 2
        ;;
    --rerank-model)
        RERANK_MODEL="$2"
        shift 2
        ;;
    --subdirs)
        TEST_SUBDIRS="$2"
        shift 2
        ;;
    --file)
        TEST_FILE="$2"
        shift 2
        ;;
    --suite)
        TEST_SUITE="$2"
        shift 2
        ;;
    --inference-mode)
        INFERENCE_MODE="$2"
        shift 2
        ;;
    --pattern)
        TEST_PATTERN="$2"
        shift 2
        ;;
    --collect-only)
        COLLECT_ONLY=true
        shift
        ;;
    --typescript-only)
        TYPESCRIPT_ONLY=true
        shift
        ;;
    --install-deps)
        INSTALL_DEPS=true
        shift
        ;;
    --client-version)
        CLIENT_VERSION="$2"
        shift 2
        ;;
    --help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown option: $1"
        usage
        exit 1
        ;;
    esac
done

# Validate required parameters
if [[ -z "$STACK_CONFIG" && "$COLLECT_ONLY" == false ]]; then
    echo "Error: --stack-config is required"
    usage
    exit 1
fi

if [[ -z "$TEST_SETUP" && -n "$TEST_SUBDIRS" && "$COLLECT_ONLY" == false ]]; then
    echo "Error: --setup is required when --subdirs is provided"
    usage
    exit 1
fi

if [[ -z "$TEST_SUITE" && -z "$TEST_SUBDIRS" && -z "$TEST_FILE" ]]; then
    echo "Error: --suite, --subdirs, or --file is required"
    exit 1
fi

if [[ -n "$TEST_FILE" && -z "$TEST_SETUP" ]]; then
    echo "Error: --setup is required when --file is provided"
    usage
    exit 1
fi

echo "=== OGX Integration Test Runner ==="
echo "Stack Config: $STACK_CONFIG"
echo "Setup: $TEST_SETUP"
echo "Text model: ${TEXT_MODEL:- (from setup)}"
echo "Vision model: ${VISION_MODEL:- (from setup)}"
echo "Rerank model: ${RERANK_MODEL:- (from setup)}"
echo "Inference Mode: $INFERENCE_MODE"
echo "Client Version: ${CLIENT_VERSION:- (none)}"
echo "Test Suite: $TEST_SUITE"
echo "Test Subdirs: $TEST_SUBDIRS"
echo "Test Pattern: $TEST_PATTERN"
echo ""

echo "Checking ogx packages"
uv pip list | grep ogx

# Set environment variables
# OGX_CLIENT_TIMEOUT is overridable per lane: the ollama base lane raises it in
# the record workflow, since its thinking model takes minutes per completion.
export OGX_CLIENT_TIMEOUT="${OGX_CLIENT_TIMEOUT:-300}"

THIS_DIR=$(dirname "$0")

if [[ -n "$TEST_SETUP" ]]; then
    EXTRA_PARAMS="--setup=$TEST_SETUP"
fi
if [[ -n "$TEXT_MODEL" ]]; then
    EXTRA_PARAMS="$EXTRA_PARAMS --text-model=$TEXT_MODEL"
fi
if [[ -n "$VISION_MODEL" ]]; then
    EXTRA_PARAMS="$EXTRA_PARAMS --vision-model=$VISION_MODEL"
fi
if [[ -n "$NON_VISION_MODEL" ]]; then
    EXTRA_PARAMS="$EXTRA_PARAMS --non-vision-model=$NON_VISION_MODEL"
fi
if [[ -n "$RERANK_MODEL" ]]; then
    EXTRA_PARAMS="$EXTRA_PARAMS --rerank-model=$RERANK_MODEL"
fi

if [[ "$COLLECT_ONLY" == true ]]; then
    EXTRA_PARAMS="$EXTRA_PARAMS --collect-only"
fi

# Apply setup-specific environment variables (needed for server startup and tests)
echo "=== Applying Setup Environment Variables ==="

# the server needs this
export OGX_TEST_INFERENCE_MODE="$INFERENCE_MODE"
export SQLITE_STORE_DIR=$(mktemp -d)
echo "Setting SQLITE_STORE_DIR: $SQLITE_STORE_DIR"

if [[ "$COLLECT_ONLY" == false ]]; then
    # Set MCP host for in-process MCP server tests
    # - For library client and server mode: localhost (both on same host)
    # - For docker mode on Linux: localhost (container uses host network, shares network namespace)
    # - For docker mode on macOS/Windows: host.docker.internal (container uses bridge network)
    if [[ "$STACK_CONFIG" == docker:* ]]; then
        if [[ "$(uname)" != "Darwin" ]] && [[ "$(uname)" != *"MINGW"* ]]; then
            # On Linux with host network mode, container shares host network namespace
            export OGX_TEST_MCP_HOST="localhost"
            echo "Setting MCP host: localhost (docker mode with host network)"
        else
            # On macOS/Windows with bridge network, need special host access
            export OGX_TEST_MCP_HOST="host.docker.internal"
            echo "Setting MCP host: host.docker.internal (docker mode with bridge network)"
        fi
    else
        export OGX_TEST_MCP_HOST="localhost"
        echo "Setting MCP host: localhost (library/server mode)"
    fi
fi

SETUP_ENV=$(PYTHONPATH=$THIS_DIR/.. python "$THIS_DIR/get_setup_env.py" --suite "$TEST_SUITE" --setup "$TEST_SETUP" --format bash)
echo "Setting up environment variables:"
echo "$SETUP_ENV"
eval "$SETUP_ENV"
echo ""

# The mock setup's models are served by the in-repo stub backend, and the
# OGX server in front of it is a plain default `ogx go`. Start the backend
# detached (skipped when one is already listening); ogx go starts later,
# once ogx is known to be on PATH. Both are stopped on exit.
MOCK_BACKEND_PID=""
OGX_GO_PID=""
cleanup_mock() {
    if [[ -n "${MOCK_BACKEND_PID:-}" ]]; then
        kill "$MOCK_BACKEND_PID" 2>/dev/null
    elif [[ -n "${MOCK_MODEL_PORT:-}" ]]; then
        # We reused a pre-existing listener, so we do not own its PID; free the
        # port by address instead of leaking the process.
        pids=$(lsof -ti :"$MOCK_MODEL_PORT" 2>/dev/null || true)
        [[ -n "$pids" ]] && kill $pids 2>/dev/null
    fi
    [[ -n "${OGX_GO_PID:-}" ]] && kill "$OGX_GO_PID" 2>/dev/null
}
if [[ "$TEST_SETUP" == mock* && "$COLLECT_ONLY" == false ]]; then
    MOCK_MODEL_PORT="${MOCK_MODEL_PORT:-8090}"
    if ! curl -sf --max-time 2 "http://127.0.0.1:${MOCK_MODEL_PORT}/v1/models" >/dev/null 2>&1; then
        nohup python3 "$THIS_DIR/mock_backend.py" --port "$MOCK_MODEL_PORT" >"mock-model-backend.log" 2>&1 &
        MOCK_BACKEND_PID=$!
    fi
    for i in $(seq 1 30); do
        if curl -sf --max-time 2 "http://127.0.0.1:${MOCK_MODEL_PORT}/v1/models" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    if ! curl -sf --max-time 2 "http://127.0.0.1:${MOCK_MODEL_PORT}/v1/models" >/dev/null 2>&1; then
        echo "Failed to start the mock model backend on port ${MOCK_MODEL_PORT}"
        exit 1
    fi
    trap cleanup_mock EXIT
fi

# Guardrails: setups that set OGX_TEST_MODERATION_ENDPOINT (the ollama setup) point the
# responses provider's moderation_endpoint at a local Llama Guard moderation shim. Recording
# needs it live; replay serves the recorded moderation responses, so it is only started when
# not replaying. --exit-with-pid stops it when this script exits.
if [[ -n "${OGX_TEST_MODERATION_ENDPOINT:-}" && "$INFERENCE_MODE" != "replay" && "$COLLECT_ONLY" == false ]]; then
    MODERATION_PORT=$(python3 -c 'import sys, urllib.parse; print(urllib.parse.urlparse(sys.argv[1]).port)' "$OGX_TEST_MODERATION_ENDPOINT")
    if ! curl -s -o /dev/null --max-time 2 "http://127.0.0.1:${MODERATION_PORT}/" 2>/dev/null; then
        nohup python3 "$THIS_DIR/moderation_shim.py" --port "$MODERATION_PORT" \
            --ollama-url "${OLLAMA_URL:-http://localhost:11434/v1}" --exit-with-pid $$ \
            >"moderation-shim.log" 2>&1 &
    fi
    for i in $(seq 1 30); do
        if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:${MODERATION_PORT}/" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if ! curl -s -o /dev/null --max-time 2 "http://127.0.0.1:${MODERATION_PORT}/" 2>/dev/null; then
        echo "Failed to start the moderation shim on port ${MODERATION_PORT} (see moderation-shim.log)"
        exit 1
    fi
    echo "Moderation shim listening on port ${MODERATION_PORT}"
fi

# Export suite and setup names for TypeScript tests
export OGX_TEST_SUITE="$TEST_SUITE"
export OGX_TEST_SETUP="$TEST_SETUP"

ROOT_DIR="$THIS_DIR/.."
cd $ROOT_DIR

# check if "ogx" and "pytest" are available. this script does not use `uv run` given
# it can be used in a pre-release environment where we have not been able to tell
# uv about pre-release dependencies properly (yet).
if [[ "$COLLECT_ONLY" == false ]] && ! command -v ogx &>/dev/null; then
    echo "ogx could not be found, ensure ogx is installed"
    exit 1
fi

if ! command -v pytest &>/dev/null; then
    echo "pytest could not be found, ensure pytest is installed"
    exit 1
fi

# For the mock setup, the OGX server is a plain default `ogx go`: the setup's
# LLAMA_CPP_SERVER_URL environment (exported above) points its
# remote::llama-cpp-server probe at the mock backend, whose model ids let it
# auto-detect the embedding model. Tests then connect via an http:// stack
# config, so this script owns the server's lifetime.
#
# Exception: when the job supplies its own `server:` stack config, the
# generic server block below starts that stack and the test clients point at
# it. Starting `ogx go` in addition would leave an idle second stack sharing
# the same SQLITE_STORE_DIR, and its job workers lease the shared jobs table,
# failing file-processing jobs whose files live in the other stack's storage
# directory ("File path does not resolve to a valid storage location").
if [[ "$TEST_SETUP" == mock* && "$COLLECT_ONLY" == false && "$STACK_CONFIG" != *"server:"* ]]; then
    OGX_GO_PORT="${OGX_GO_PORT:-8321}"
    # --insecure --no-auth: plain http without auth, so the test clients need
    # no certificate or key handling (the secure-by-default modes are covered
    # elsewhere).
    nohup ogx go --port "$OGX_GO_PORT" --host 127.0.0.1 --insecure --no-auth --skip-install-deps >"ogx-go.log" 2>&1 &
    OGX_GO_PID=$!
    for i in $(seq 1 60); do
        if curl -sf --max-time 2 "http://localhost:${OGX_GO_PORT}/v1/models" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$OGX_GO_PID" 2>/dev/null; then
            break
        fi
        sleep 2
    done
    if ! curl -sf --max-time 2 "http://localhost:${OGX_GO_PORT}/v1/models" >/dev/null 2>&1; then
        echo "Failed to start ogx go on port ${OGX_GO_PORT}"
        cat ogx-go.log
        exit 1
    fi
    echo "ogx go is ready on port ${OGX_GO_PORT}"
fi

# Manage the ogx-client package to mirror CI's client-version input
# (.github/actions/install-ogx-client). 'latest' generates the SDK from this
# checkout and installs it over the PyPI pin; 'published' verifies the
# uv.lock-resolved PyPI version is installed. This never runs `uv sync` or
# `uv run`: a re-sync would revert a locally installed client back to the
# lockfile's PyPI pin.
ensure_client_version() {
    local sdk_dir="$ROOT_DIR/client-sdks/openapi/sdks/python"

    case "$CLIENT_VERSION" in
    latest)
        if ! command -v java &>/dev/null || ! command -v node &>/dev/null; then
            echo "Failed to run --client-version latest: java and node are required" >&2
            return 1
        fi
        if ! command -v openapi-generator-cli &>/dev/null && ! command -v openapi-generator &>/dev/null; then
            echo "Failed to run --client-version latest: openapi-generator-cli is required (npm install -g @openapitools/openapi-generator-cli)" >&2
            return 1
        fi
        echo "=== Generating ogx-client SDK from checkout ==="
        if ! make -C "$ROOT_DIR/client-sdks/openapi" sdk OPEN=0; then
            echo "Failed to generate ogx-client SDK" >&2
            return 1
        fi
        echo "Installing ogx-client from: $sdk_dir"
        if ! uv pip install --upgrade "$sdk_dir"; then
            echo "Failed to install ogx-client from $sdk_dir" >&2
            return 1
        fi
        local expected
        expected=$(grep -m1 '^version = ' "$sdk_dir/pyproject.toml" | cut -d'"' -f2)
        if ! verify_client_version "$expected"; then
            return 1
        fi
        ;;
    published)
        if ! verify_client_version "" --lock; then
            return 1
        fi
        ;;
    *)
        echo "Unknown client-version: $CLIENT_VERSION (expected 'latest' or 'published')" >&2
        return 1
        ;;
    esac

    # Soft check: flag if the dev packages are not editable installs
    local pkg
    for pkg in ogx ogx-api; do
        if uv pip show "$pkg" >/dev/null 2>&1; then
            if ! uv pip show "$pkg" | grep -qi "editable"; then
                echo "Warning: $pkg is not an editable install (run 'uv sync' to install from this checkout)"
            fi
        fi
    done
    echo "Installed ogx packages:"
    uv pip list | grep ogx
    return 0
}

# Verify the installed ogx-client version. With $2 == "--lock", verify
# against the version pinned in uv.lock; otherwise verify against $1.
verify_client_version() {
    local expected="$1"
    local installed
    installed=$(uv pip show ogx-client 2>/dev/null | awk '/^Version:/ {print $2}')
    if [[ -z "$installed" ]]; then
        echo "ogx-client is not installed. Run 'uv sync --all-groups' first." >&2
        return 1
    fi
    if [[ "${2:-}" == "--lock" ]]; then
        expected=$(awk '/^name = "ogx-client"$/{getline; if ($0 ~ /^version = /) {print; exit}}' "$ROOT_DIR/uv.lock" | cut -d'"' -f2)
        if [[ -z "$expected" ]]; then
            echo "Failed to determine the ogx-client version pinned in uv.lock" >&2
            return 1
        fi
    fi
    if [[ "$installed" != "$expected" ]]; then
        echo "ogx-client version mismatch: installed=$installed expected=$expected" >&2
        echo "Run 'uv sync --all-groups' to install the expected version." >&2
        return 1
    fi
    echo "✅ ogx-client $installed matches expected version"
    return 0
}

# Preflight: ensure the client version matches the requested mode.
# Skipped for typescript-only runs (the TS client is managed separately via TS_CLIENT_PATH).
if [[ -n "$CLIENT_VERSION" && "$TYPESCRIPT_ONLY" == false ]]; then
    ensure_client_version || exit 1
fi

# Function to check that the provider dependencies for a stack config are
# installed, mirroring the CI setup step in .github/actions/setup-test-environment
#   ogx stack list-deps <config> | xargs -L1 uv pip install
# which is not visible to local runs. With INSTALL_DEPS=true, missing
# dependencies are installed automatically; otherwise the function fails with
# the exact command to run.
check_provider_dependencies() {
    local config_name="$1"

    local deps_output
    if ! deps_output=$(ogx stack list-deps "$config_name" 2>/dev/null); then
        echo "Warning: Could not determine dependencies for '$config_name', skipping dependency check"
        return 0
    fi

    local installed
    installed=" $(uv pip list --format=freeze 2>/dev/null | cut -d= -f1 | tr '[:upper:]' '[:lower:]' | sed 's/[_.]/-/g' | tr '\n' ' ')"

    local missing=()
    local token name skip_next=false
    for token in $deps_output; do
        if $skip_next; then
            skip_next=false
            continue
        fi
        case "$token" in
        --*)
            # Skip pip flags and their values (e.g. --extra-index-url <url>)
            skip_next=true
            continue
            ;;
        -*)
            continue
            ;;
        esac
        # Strip extras, version specifiers, and environment markers to get the package name
        name=$(echo "$token" | sed -E 's/\[.*\]//; s/[<>=!~;].*//' | tr '[:upper:]' '[:lower:]' | sed 's/[_.]/-/g')
        if [[ -n "$name" && ! "$installed" == *" $name "* ]]; then
            missing+=("$token")
        fi
    done

    if [[ ${#missing[@]} -eq 0 ]]; then
        echo "✅ All provider dependencies for '$config_name' are installed"
        return 0
    fi

    if [[ "$INSTALL_DEPS" == true ]]; then
        echo "Installing missing provider dependencies: ${missing[*]}"
        if ! ogx stack list-deps "$config_name" | xargs -L1 uv pip install; then
            echo "Failed to install provider dependencies for '$config_name'" >&2
            return 1
        fi
        return 0
    fi

    echo "❌ Missing required provider dependencies for '$config_name':"
    for token in "${missing[@]}"; do
        echo "   - $token"
    done
    echo ""
    echo "Install them with (the same step CI runs):"
    echo "    ogx stack list-deps $config_name | xargs -L1 uv pip install"
    echo ""
    echo "Or re-run this script with --install-deps to install them automatically."
    return 1
}

# Preflight: ensure provider dependencies are installed for the stack config.
# Skipped for docker configs (dependencies are baked into the image), remote
# http configs, and collect-only runs.
if [[ "$COLLECT_ONLY" == false && -n "$STACK_CONFIG" ]]; then
    case "$STACK_CONFIG" in
    docker:* | http://*)
        ;;
    server:*)
        check_provider_dependencies "${STACK_CONFIG#server:}" || exit 1
        ;;
    *)
        check_provider_dependencies "$STACK_CONFIG" || exit 1
        ;;
    esac
fi

# Helper function to find next available port
find_available_port() {
    local start_port=$1
    local port=$start_port
    for ((i = 0; i < 100; i++)); do
        if ! lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
            echo $port
            return 0
        fi
        ((port++))
    done
    echo "Failed to find available port starting from $start_port" >&2
    return 1
}

run_client_ts_tests() {
    if ! command -v npm &>/dev/null; then
        echo "npm could not be found; ensure Node.js is installed"
        return 1
    fi

    pushd tests/integration/client-typescript >/dev/null

    # Determine if TS_CLIENT_PATH is a directory path or an npm version
    if [[ -d "$TS_CLIENT_PATH" ]]; then
        # It's a directory path - use local checkout
        if [[ ! -f "$TS_CLIENT_PATH/package.json" ]]; then
            echo "Error: $TS_CLIENT_PATH exists but doesn't look like ogx-client-typescript (no package.json)"
            popd >/dev/null
            return 1
        fi
        echo "Using local ogx-client-typescript from: $TS_CLIENT_PATH"

        # Build the TypeScript client first
        echo "Building TypeScript client..."
        pushd "$TS_CLIENT_PATH" >/dev/null
        npm install --silent
        npm run build --silent
        popd >/dev/null

        # Install other dependencies first
        if [[ "${CI:-}" == "true" || "${CI:-}" == "1" ]]; then
            npm ci --silent
        else
            npm install --silent
        fi

        # Then install the client from local directory
        echo "Installing ogx-client from: $TS_CLIENT_PATH"
        npm install "$TS_CLIENT_PATH" --silent
    else
        # It's an npm version specifier - install from npm
        # (no --silent: it suppresses even npm errors, which hid this install's ETARGET failure from CI logs)
        echo "Installing ogx-client@${TS_CLIENT_PATH} from npm"
        if [[ "${CI:-}" == "true" || "${CI:-}" == "1" ]]; then
            npm ci --silent
            npm install "ogx-client@${TS_CLIENT_PATH}"
        else
            npm install "ogx-client@${TS_CLIENT_PATH}"
        fi
    fi

    # Verify installation
    echo "Verifying ogx-client installation..."
    if npm list ogx-client 2>/dev/null | grep -q ogx-client; then
        echo "✅ ogx-client successfully installed"
        npm list ogx-client
    else
        echo "❌ ogx-client not found in node_modules"
        echo "Installed packages:"
        npm list --depth=0
        popd >/dev/null
        return 1
    fi

    echo "Running TypeScript tests for suite $TEST_SUITE (setup $TEST_SETUP)"
    npm test

    popd >/dev/null
}

# Start OGX Server if needed
if [[ "$STACK_CONFIG" == *"server:"* && "$COLLECT_ONLY" == false ]]; then
    # Find an available port for the server
    OGX_PORT=$(find_available_port 8321)
    if [[ $? -ne 0 ]]; then
        echo "Error: $OGX_PORT"
        exit 1
    fi
    export OGX_PORT
    export TEST_API_BASE_URL="http://localhost:$OGX_PORT"
    echo "Will use port: $OGX_PORT"

    stop_server() {
        echo "Stopping OGX Server..."
        pids=$(lsof -i :$OGX_PORT 2>/dev/null | awk 'NR>1 {print $2}' || true)
        if [[ -n "$pids" ]]; then
            echo "Killing OGX Server processes: $pids"
            kill -9 $pids
        else
            echo "No OGX Server processes found ?!"
        fi
        echo "OGX Server stopped"
    }

    echo "=== Starting OGX Server ==="
    export OGX_LOG_WIDTH=120

    # Configure telemetry collector for server mode
    # Use a fixed port for the OTEL collector so the server can connect to it
    COLLECTOR_PORT=4317
    export OGX_TEST_COLLECTOR_PORT="${COLLECTOR_PORT}"
    # Disabled: https://github.com/ogx-ai/ogx/issues/4089
    #export OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:${COLLECTOR_PORT}"
    export OTEL_EXPORTER_OTLP_PROTOCOL="http/protobuf"
    export OTEL_BSP_SCHEDULE_DELAY="200"
    export OTEL_BSP_EXPORT_TIMEOUT="2000"
    export OTEL_METRIC_EXPORT_INTERVAL="200"

    # Start the standalone metrics scrape server (default port 9464) so the metrics
    # endpoint integration tests (tests/integration/inspect/test_metrics_endpoint.py) can
    # scrape it. Exported so both the server process and the pytest process observe the flag.
    export OGX_METRICS_ENDPOINT_ENABLED="1"

    # remove "server:" from STACK_CONFIG
    stack_config=$(echo "$STACK_CONFIG" | sed 's/^server://')
    nohup ogx run $stack_config --insecure >server-main.log 2>&1 &

    echo "Waiting for OGX Server to start on port $OGX_PORT..."
    for i in {1..60}; do
        if curl -s http://localhost:$OGX_PORT/v1/health 2>/dev/null | grep -q "OK"; then
            echo "✅ OGX Server started successfully"
            break
        fi
        if [[ $i -eq 60 ]]; then
            echo "❌ OGX Server failed to start"
            echo "Server logs:"
            cat server-main.log
            exit 1
        fi
        sleep 1
    done
    # Verify IPv6 loopback connectivity
    if curl -s http://[::1]:$OGX_PORT/v1/health 2>/dev/null | grep -q "OK"; then
        echo "✅ OGX Server is accessible on IPv6 loopback"
    else
        echo "❌ OGX Server is not accessible on IPv6 loopback"
        echo "Server logs:"
        cat server-main.log
        exit 1
    fi
    echo ""

    trap stop_server EXIT ERR INT TERM
fi

# Start Docker Container if needed
if [[ "$STACK_CONFIG" == *"docker:"* && "$COLLECT_ONLY" == false ]]; then
    stop_container() {
        echo "Stopping Docker container..."
        container_name="ogx-test-$DISTRO"
        if docker ps -a --format '{{.Names}}' | grep -q "^${container_name}$"; then
            echo "Dumping container logs before stopping..."
            docker logs "$container_name" >"docker-${DISTRO}-${INFERENCE_MODE}.log" 2>&1 || true
            echo "Stopping and removing container: $container_name"
            docker stop "$container_name" 2>/dev/null || true
            docker rm "$container_name" 2>/dev/null || true
        else
            echo "No container named $container_name found"
        fi
        echo "Docker container stopped"
    }

    # Extract distribution name from docker:distro format
    DISTRO=$(echo "$STACK_CONFIG" | sed 's/^docker://')
    # Find an available port for the docker container
    OGX_PORT=$(find_available_port 8321)
    if [[ $? -ne 0 ]]; then
        echo "Error: $OGX_PORT"
        exit 1
    fi
    export OGX_PORT
    export TEST_API_BASE_URL="http://localhost:$OGX_PORT"
    echo "Will use port: $OGX_PORT"

    echo "=== Building Docker Image for distribution: $DISTRO ==="
    containerfile="$ROOT_DIR/containers/Containerfile"
    if [[ ! -f "$containerfile" ]]; then
        echo "❌ Containerfile not found at $containerfile"
        exit 1
    fi

    build_cmd=(
        docker
        build
        "$ROOT_DIR"
        -f "$containerfile"
        --tag "localhost/distribution-$DISTRO:dev"
        --build-arg "DISTRO_NAME=$DISTRO"
        --build-arg "INSTALL_MODE=editable"
        --build-arg "OGX_DIR=/workspace"
    )

    # Pass UV index configuration for release branches
    if [[ -n "${UV_EXTRA_INDEX_URL:-}" ]]; then
        echo "Adding UV_EXTRA_INDEX_URL to docker build: $UV_EXTRA_INDEX_URL"
        build_cmd+=(--build-arg "UV_EXTRA_INDEX_URL=$UV_EXTRA_INDEX_URL")
    fi
    if [[ -n "${UV_INDEX_STRATEGY:-}" ]]; then
        echo "Adding UV_INDEX_STRATEGY to docker build: $UV_INDEX_STRATEGY"
        build_cmd+=(--build-arg "UV_INDEX_STRATEGY=$UV_INDEX_STRATEGY")
    fi

    if ! "${build_cmd[@]}"; then
        echo "❌ Failed to build Docker image"
        exit 1
    fi

    echo ""
    echo "=== Starting Docker Container ==="
    container_name="ogx-test-$DISTRO"

    # Stop and remove existing container if it exists
    docker stop "$container_name" 2>/dev/null || true
    docker rm "$container_name" 2>/dev/null || true

    # Configure telemetry collector port shared between host and container
    COLLECTOR_PORT=4317
    export OGX_TEST_COLLECTOR_PORT="${COLLECTOR_PORT}"

    # Build environment variables for docker run
    DOCKER_ENV_VARS=""
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OGX_TEST_INFERENCE_MODE=$INFERENCE_MODE"
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OGX_TEST_MCP_HOST=${OGX_TEST_MCP_HOST:-host.docker.internal}"
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OTEL_SDK_DISABLED=true"
    # Disabled: https://github.com/ogx-ai/ogx/issues/4089
    #DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:${COLLECTOR_PORT}"
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OTEL_METRIC_EXPORT_INTERVAL=200"
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OTEL_BSP_SCHEDULE_DELAY=200"
    DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OTEL_BSP_EXPORT_TIMEOUT=2000"

    # Pass through API keys if they exist
    [ -n "${TOGETHER_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e TOGETHER_API_KEY=$TOGETHER_API_KEY"
    [ -n "${FIREWORKS_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e FIREWORKS_API_KEY=$FIREWORKS_API_KEY"
    [ -n "${TAVILY_SEARCH_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e TAVILY_SEARCH_API_KEY=$TAVILY_SEARCH_API_KEY"
    [ -n "${OPENAI_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OPENAI_API_KEY=$OPENAI_API_KEY"
    [ -n "${AZURE_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AZURE_API_KEY=$AZURE_API_KEY"
    [ -n "${AZURE_API_BASE:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AZURE_API_BASE=$AZURE_API_BASE"
    [ -n "${WATSONX_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e WATSONX_API_KEY=$WATSONX_API_KEY"
    [ -n "${THEGRID_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e THEGRID_API_KEY=$THEGRID_API_KEY"
    [ -n "${WATSONX_BASE_URL:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e WATSONX_BASE_URL=$WATSONX_BASE_URL"
    [ -n "${WATSONX_PROJECT_ID:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e WATSONX_PROJECT_ID=$WATSONX_PROJECT_ID"
    [ -n "${ANTHROPIC_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY"
    [ -n "${GROQ_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e GROQ_API_KEY=$GROQ_API_KEY"
    [ -n "${GEMINI_API_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e GEMINI_API_KEY=$GEMINI_API_KEY"
    [ -n "${OLLAMA_URL:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e OLLAMA_URL=$OLLAMA_URL"
    [ -n "${AWS_BEDROCK_BEARER_TOKEN:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_BEDROCK_BEARER_TOKEN=$AWS_BEDROCK_BEARER_TOKEN"
    [ -n "${AWS_BEARER_TOKEN_BEDROCK:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_BEARER_TOKEN_BEDROCK=$AWS_BEARER_TOKEN_BEDROCK"
    [ -n "${AWS_DEFAULT_REGION:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION"
    [ -n "${AWS_ACCESS_KEY_ID:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID"
    [ -n "${AWS_SECRET_ACCESS_KEY:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY"
    [ -n "${AWS_SESSION_TOKEN:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_SESSION_TOKEN=$AWS_SESSION_TOKEN"
    [ -n "${AWS_ROLE_ARN:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_ROLE_ARN=$AWS_ROLE_ARN"
    [ -n "${AWS_WEB_IDENTITY_TOKEN_FILE:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_WEB_IDENTITY_TOKEN_FILE=$AWS_WEB_IDENTITY_TOKEN_FILE"
    [ -n "${AWS_ROLE_SESSION_NAME:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e AWS_ROLE_SESSION_NAME=$AWS_ROLE_SESSION_NAME"
    [ -n "${VERTEX_AI_PROJECT:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e VERTEX_AI_PROJECT=$VERTEX_AI_PROJECT"
    [ -n "${VERTEX_AI_LOCATION:-}" ] && DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e VERTEX_AI_LOCATION=$VERTEX_AI_LOCATION"

    if [[ "$TEST_SETUP" == "vllm" ]]; then
        DOCKER_ENV_VARS="$DOCKER_ENV_VARS -e VLLM_URL=http://localhost:8000/v1"
    fi

    # Determine the actual image name (may have localhost/ prefix)
    IMAGE_NAME=$(docker images --format "{{.Repository}}:{{.Tag}}" | grep "distribution-$DISTRO:dev$" | head -1)
    if [[ -z "$IMAGE_NAME" ]]; then
        echo "❌ Error: Could not find image for distribution-$DISTRO:dev"
        exit 1
    fi
    echo "Using image: $IMAGE_NAME"

    # On macOS/Darwin, --network host doesn't work as expected due to Docker running in a VM
    # Use regular port mapping instead
    NETWORK_MODE=""
    PORT_MAPPINGS=""
    ADD_HOST_FLAG=""
    if [[ "$(uname)" != "Darwin" ]] && [[ "$(uname)" != *"MINGW"* ]]; then
        NETWORK_MODE="--network host"
        # On Linux with host network, also add host.docker.internal mapping for consistency
        ADD_HOST_FLAG="--add-host=host.docker.internal:host-gateway"
    else
        # On non-Linux (macOS, Windows), need explicit port mappings for both app and telemetry
        PORT_MAPPINGS="-p $OGX_PORT:$OGX_PORT -p $COLLECTOR_PORT:$COLLECTOR_PORT"
        echo "Using bridge networking with port mapping (non-Linux)"
    fi

    docker run -d $NETWORK_MODE --name "$container_name" \
        $PORT_MAPPINGS \
        $ADD_HOST_FLAG \
        $DOCKER_ENV_VARS \
        "$IMAGE_NAME" \
        --port $OGX_PORT

    echo "Waiting for Docker container to start..."
    for i in {1..60}; do
        if curl -s http://localhost:$OGX_PORT/v1/health 2>/dev/null | grep -q "OK"; then
            echo "✅ Docker container started successfully"
            break
        fi
        if [[ $i -eq 60 ]]; then
            echo "❌ Docker container failed to start"
            echo "Container logs:"
            docker logs "$container_name"
            exit 1
        fi
        sleep 1
    done
    echo ""

    # Update STACK_CONFIG to point to the running container
    STACK_CONFIG="http://localhost:$OGX_PORT"

    trap stop_container EXIT ERR INT TERM
fi

# Run tests
echo "=== Running Integration Tests ==="
EXCLUDE_TESTS="builtin_tool or code_interpreter or test_rag"

PYTEST_PATTERN="not( $EXCLUDE_TESTS )"
if [[ -n "$TEST_PATTERN" ]]; then
    PYTEST_PATTERN="${PYTEST_PATTERN} and $TEST_PATTERN"
fi

echo "Test subdirs to run: $TEST_SUBDIRS"
echo "Test file to run: ${TEST_FILE:- (none)}"

if [[ -n "$TEST_FILE" ]]; then
    if [[ ! -f "$TEST_FILE" ]]; then
        echo "Error: Test file not found: $TEST_FILE"
        exit 1
    fi
    PYTEST_TARGET="$TEST_FILE"
elif [[ -n "$TEST_SUBDIRS" ]]; then
    # Collect all test files for the specified test types
    TEST_FILES=""
    for test_subdir in $(echo "$TEST_SUBDIRS" | tr ',' '\n'); do
        if [[ -d "tests/integration/$test_subdir" ]]; then
            # Find all Python test files in this directory
            test_files=$(find tests/integration/$test_subdir -name "test_*.py" -o -name "*_test.py")
            if [[ -n "$test_files" ]]; then
                TEST_FILES="$TEST_FILES $test_files"
                echo "Added test files from $test_subdir: $(echo $test_files | wc -w) files"
            fi
        else
            echo "Warning: Directory tests/integration/$test_subdir does not exist"
        fi
    done

    if [[ -z "$TEST_FILES" ]]; then
        echo "No test files found for the specified test types"
        exit 1
    fi

    echo ""
    echo "=== Running all collected tests in a single pytest command ==="
    echo "Total test files: $(echo $TEST_FILES | wc -w)"

    PYTEST_TARGET="$TEST_FILES"
else
    PYTEST_TARGET="tests/integration/"
    EXTRA_PARAMS="$EXTRA_PARAMS --suite=$TEST_SUITE"
fi

set +e
set -x

STACK_CONFIG_ARG=""
if [[ -n "$STACK_CONFIG" ]]; then
    STACK_CONFIG_ARG="--stack-config=$STACK_CONFIG"
fi

# Run Python tests unless typescript-only mode.
# The embedding and rerank models come from the setup defaults (tests/integration/suites.py)
# so setups with a remote provider can record/replay embedding and rerank calls.
if [[ "$TYPESCRIPT_ONLY" == "false" ]]; then
    pytest -s -v $PYTEST_TARGET \
        $STACK_CONFIG_ARG \
        --inference-mode="$INFERENCE_MODE" \
        -k "$PYTEST_PATTERN" \
        $EXTRA_PARAMS \
        --color=yes \
        --capture=tee-sys
    exit_code=$?
else
    echo "Skipping Python tests (--typescript-only mode)"
    exit_code=0
fi

set +x
set -e

if [ $exit_code -eq 0 ]; then
    echo "✅ All tests completed successfully"
elif [ $exit_code -eq 5 ]; then
    echo "⚠️ No tests collected (pattern matched no tests)"
else
    echo "❌ Tests failed"
    echo ""
    # Output server or container logs based on stack config
    if [[ "$STACK_CONFIG" == *"server:"* && -f "server-main.log" ]]; then
        echo "--- Server side failures can be located inside server-main.log (available from artifacts on CI) ---"
    elif [[ "$STACK_CONFIG" == *"docker:"* ]]; then
        docker_log_file="docker-${DISTRO}-${INFERENCE_MODE}.log"
        if [[ -f "$docker_log_file" ]]; then
            echo "--- Server side failures can be located inside $docker_log_file (available from artifacts on CI) ---"
        fi
    fi

    exit 1
fi

# Run TypeScript client tests if TS_CLIENT_PATH is set (only meaningful against a real server)
if [[ $exit_code -eq 0 && -n "${TS_CLIENT_PATH:-}" ]] \
    && ([[ "$STACK_CONFIG" == server:* ]] || [[ "$STACK_CONFIG" == docker:* ]] || [[ "$STACK_CONFIG" == http://* ]]); then
    run_client_ts_tests
fi

# Optional post-command (e.g. auth tests) while server is still up; runs before EXIT trap
if [[ $exit_code -eq 0 && -n "${INTEGRATION_TESTS_POST_CMD:-}" ]]; then
    echo ""
    echo "=== Running post command (server still up) ==="
    eval "$INTEGRATION_TESTS_POST_CMD"
    exit_code=$?
fi

echo ""
echo "=== Integration Tests Complete ==="
