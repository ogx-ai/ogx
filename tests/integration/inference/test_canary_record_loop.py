# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Canary test for the record-if-missing loop (PR #7329).

Unlike the earlier canary case (a deleted existing recording), this test
does not exist on main at all, so no recording for it can exist anywhere:
its request hash is brand new. The expected loop behavior on the first
replay run of the canary branch:

1. this test fails with "Recording not found" (there is nothing to replay),
2. the triage step attributes the miss to this test's function name and
   dispatches a record run narrowed to that pattern,
3. the record lane records the single request below and the companion
   commit workflow commits the new recording file,
4. the re-run of the replay is green.

If this file ever lands on main, it is an ordinary (if tiny) chat
completion test and safe to keep.
"""

from ..helpers import reasoning_effort_steering


def test_canary_missing_recording(ogx_client):
    # The ollama model is a thinking model; steer it the same way the other
    # chat-completion tests do (reasoning_effort "low"), or the thinking
    # output consumes the token budget and the visible content comes back
    # empty. No max_tokens: let generation end at EOS so content is
    # guaranteed to fit.
    response = ogx_client.chat.completions.create(
        model="ollama/qwen3.5:0.8b",
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        **reasoning_effort_steering("ollama/qwen3.5:0.8b"),
    )
    assert len(response.choices[0].message.content or "") > 0
