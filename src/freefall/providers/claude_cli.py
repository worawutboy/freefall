"""Claude plan provider: plans through the user's own Claude Code CLI.

`claude-cli:<model>` runs the `claude` the user already installed and signed
in with, so a Claude plan works as the planner with no API key (the Live
backend, live/claude_cli.py, does the same for voice). Freefall never calls
the Messages API itself and never reads the CLI's credentials.

The CLI runs locked down, with the same trust rules as the ChatGPT provider
(providers/chatgpt.py): the binary comes from `find_claude` (trusted owner,
never installed by Freefall), tools, MCP servers and settings files are off,
nothing is saved, the environment is trimmed (no API keys; only
ANTHROPIC_BASE_URL is passed on when configured) and the working folder is a
fresh empty temp folder. The CLI answers in plain text; those lines go through
the same LineParser, safety gate and mode as every other provider.

Each `stream()` call is one short-lived CLI process: the brain sends the whole
context every turn, so no history is kept in the CLI.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
from typing import Any, AsyncIterator, Sequence

from ..live.claude_cli import INSTALL_HINT, claude_env, find_claude
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import ProcessTransport

DEFAULT_MODEL = "sonnet"
SIGN_IN_HINT = "Run `claude` once in Terminal to sign in."
_SIGNED_OUT = re.compile(r"log(ged)? ?in|not authenticated|authentication|credential|\b401\b", re.I)


def build_input(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, dict]:
    """(system prompt, stream-json user message). Images first, then the text."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": text or "Look at the screen and choose the next commands."})
    return system, {"type": "user", "message": {"role": "user", "content": content}}


class ClaudeCliProvider:
    """Plans with the user's Claude plan through their own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, model: str = "", *, claude: str | None, base_url: str = "", turn_timeout_s: float = 90.0):
        self.model = DEFAULT_MODEL if model in ("", "default") else model
        self.name = f"claude-cli:{self.model}"
        self.claude = claude
        self.base_url = base_url
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def _argv(self, system: str) -> list[str]:
        assert self.claude
        argv = [
            self.claude,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--model",
            self.model,
        ]
        # ponytail: max_tokens is not passed on; the CLI has no per-call flag for it.
        return argv + ["--system-prompt", system] if system else argv

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),  # Freefall planners answer in command lines, not tool calls
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        if not self.claude:
            raise ProviderError(INSTALL_HINT)
        system, user = build_input(messages, images)
        tmp = tempfile.mkdtemp(prefix="freefall-claude-")
        proc = ProcessTransport(self._argv(system), cwd=tmp, env=claude_env(self.claude, self.base_url))
        finished = False
        streamed = False
        try:
            try:
                await proc.start()
            except ProviderError:  # ProcessTransport words it for Codex
                raise ProviderError("could not start the Claude CLI. " + INSTALL_HINT) from None
            try:
                await proc.send(user)
            except ProviderError:
                raise ProviderError("the Claude CLI closed its input before the turn") from None
            self.timing.mark_headers()
            # A deadline per read, never around the yield (it would cancel the
            # brain's own task); asyncio.timeout, not wait_for (see chatgpt.py).
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            while True:
                try:
                    async with asyncio.timeout_at(deadline):
                        msg = await proc.recv()
                except TimeoutError:
                    raise ProviderError(f"the Claude turn took longer than {self.turn_timeout_s:.0f} s") from None
                if msg is None:
                    tail = proc.stderr_tail()
                    raise ProviderError("the Claude CLI stopped before it answered" + (f": {tail}" if tail else ""))
                kind = msg.get("type")
                if kind == "stream_event":
                    ev = msg.get("event") or {}
                    delta = ev.get("delta") or {}
                    text = str(delta.get("text") or "")
                    if ev.get("type") == "content_block_delta" and delta.get("type") == "text_delta" and text:
                        self.timing.mark_token()
                        streamed = True
                        yield text
                elif kind == "result":
                    finished = True
                    self._on_result(msg, streamed)
                    if not streamed and not msg.get("is_error") and str(msg.get("result") or "").strip():
                        self.timing.mark_token()
                        yield str(msg["result"])
                    break
        finally:
            # Stopped early (Esc, a new utterance, an error): kill our own child now.
            if not finished and proc.proc is not None and proc.proc.returncode is None:
                try:
                    proc.proc.kill()
                except ProcessLookupError:
                    pass
            await proc.close()
            shutil.rmtree(tmp, ignore_errors=True)
            self.timing.mark_done()

    def _on_result(self, msg: dict[str, Any], streamed: bool) -> None:
        u = msg.get("usage") or {}
        self.timing.input_tokens = sum(
            int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        self.timing.output_tokens = int(u.get("output_tokens") or 0)
        if msg.get("is_error"):
            why = str(msg.get("result") or "error")[:200]
            hint = f" {SIGN_IN_HINT}" if _SIGNED_OUT.search(why) else ""
            raise ProviderError(f"Claude CLI: {why}.{hint}")


def create(model: str, config: Any) -> ClaudeCliProvider:
    return ClaudeCliProvider(model, claude=find_claude(config), base_url=config.base_url_unchecked("claude-cli"))
