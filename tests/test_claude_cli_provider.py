"""`claude-cli:` planner provider: a fake `claude` executable (no network, no real CLI)."""

import asyncio
import json
import os
import sys
import time

import pytest

from freefall.cli import _key_vendor, _vendor_has_key
from freefall.config import Config
from freefall.providers import get_provider
from freefall.providers.base import ProviderError
from freefall.providers.claude_cli import ClaudeCliProvider
from freefall.types import Frame, Message

FAKE = """#!{python}
import json, os, sys, time
mode = {mode!r}
open({log!r}, "w").write(json.dumps({{
    "argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(), "pid": os.getpid(),
    "stdin": json.loads(sys.stdin.readline()),
}}))
def out(m):
    sys.stdout.write(json.dumps(m) + "\\n"); sys.stdout.flush()
if mode == "hang":
    time.sleep(60)
if mode == "error":
    out({{"type": "result", "is_error": True, "result": "Not logged in", "usage": {{}}}})
    sys.exit(1)
if mode == "die":
    sys.exit(3)
for part in ["press cm", "d+t\\n", 'done "ok"\\n']:
    out({{"type": "stream_event", "event": {{"type": "content_block_delta", "index": 0,
        "delta": {{"type": "text_delta", "text": part}}}}}})
out({{"type": "result", "is_error": False, "result": "press cmd+t", "usage": {{"input_tokens": 7,
    "cache_read_input_tokens": 3, "output_tokens": 4}}}})
"""


def fake(tmp_path, mode="ok"):
    exe = tmp_path / "claude"
    log = tmp_path / "log.json"
    exe.write_text(FAKE.format(python=sys.executable, mode=mode, log=str(log)), encoding="utf-8")
    exe.chmod(0o755)
    return str(exe), log


def collect(p, messages, **kw):
    async def run():
        return [d async for d in p.stream(messages, **kw)]

    return asyncio.run(run())


MSGS = [Message("system", "You are Freefall."), Message("user", "open a tab")]


def test_streams_text_deltas_and_locks_the_cli_down(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    exe, log = fake(tmp_path)
    p = ClaudeCliProvider("sonnet", claude=exe, base_url="http://127.0.0.1:8787")
    img = Frame(b"\xff\xd8jpeg", 10, 10, 0.0)
    got = collect(p, MSGS, images=[img])
    assert got == ["press cm", "d+t\n", 'done "ok"\n']
    seen = json.loads(log.read_text())
    argv = seen["argv"]
    for flag in ("-p", "--strict-mcp-config", "--no-session-persistence", "--verbose", "--include-partial-messages"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--system-prompt") + 1] == "You are Freefall."  # system via the flag, not the user turn
    blocks = seen["stdin"]["message"]["content"]
    assert [b["type"] for b in blocks] == ["image", "text"]  # images before text
    assert blocks[0]["source"]["media_type"] == "image/jpeg" and blocks[1]["text"] == "open a tab"
    assert "You are Freefall" not in json.dumps(blocks)
    assert not [k for k in seen["env"] if k.endswith("_API_KEY")]
    assert seen["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert not os.path.exists(seen["cwd"])  # fresh temp folder, removed after the call
    assert (p.timing.input_tokens, p.timing.output_tokens) == (10, 4) and p.timing.first_token_at
    assert p.timing.done_at


def test_conversation_is_role_labelled(tmp_path):
    exe, log = fake(tmp_path)
    msgs = [*MSGS, Message("assistant", "ok"), Message("user", "again")]
    collect(ClaudeCliProvider(claude=exe), msgs)
    text = json.loads(log.read_text())["stdin"]["message"]["content"][-1]["text"]
    assert text == "[user]\nopen a tab\n\n[assistant]\nok\n\n[user]\nagain"


def test_cli_error_result_is_a_provider_error_with_sign_in_hint(tmp_path):
    exe, _ = fake(tmp_path, "error")
    with pytest.raises(ProviderError, match="Not logged in.*claude"):
        collect(ClaudeCliProvider(claude=exe), MSGS)


def test_cli_exit_without_result_is_a_provider_error(tmp_path):
    exe, _ = fake(tmp_path, "die")
    with pytest.raises(ProviderError, match="stopped before it answered"):
        collect(ClaudeCliProvider(claude=exe), MSGS)


def test_missing_binary_says_how_to_install(tmp_path):
    with pytest.raises(ProviderError, match="trusted Claude CLI"):
        collect(ClaudeCliProvider(claude=None), MSGS)
    with pytest.raises(ProviderError, match="Claude CLI"):
        collect(ClaudeCliProvider(claude=str(tmp_path / "nope")), MSGS)


def test_cancel_kills_the_child_by_its_own_pid(tmp_path):
    exe, log = fake(tmp_path, "hang")

    async def run():
        task = asyncio.create_task(_drain(ClaudeCliProvider(claude=exe)))
        for _ in range(100):
            if log.exists() and log.read_text().endswith("}"):
                break
            await asyncio.sleep(0.05)
        pid = json.loads(log.read_text())["pid"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    pid = asyncio.run(run())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail("the CLI child is still running after cancellation")


async def _drain(p):
    async for _ in p.stream(MSGS):
        pass


def test_turn_timeout(tmp_path):
    exe, _ = fake(tmp_path, "hang")
    with pytest.raises(ProviderError, match="took longer"):
        collect(ClaudeCliProvider(claude=exe, turn_timeout_s=0.5), MSGS)


def test_registry_needs_no_model_and_no_key(tmp_path):
    exe, _ = fake(tmp_path)
    p = get_provider("claude-cli:", Config(claude_bin=exe))
    assert isinstance(p, ClaudeCliProvider) and p.name == "claude-cli:sonnet" and p.claude == exe
    assert get_provider("claude-cli:haiku", Config(claude_bin=exe)).name == "claude-cli:haiku"
    assert _key_vendor("claude-cli:sonnet") is None and _vendor_has_key(Config(), "claude-cli:sonnet")
