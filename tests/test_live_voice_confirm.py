"""Live: the user's own spoken yes or no answers a pending confirmation.

Only the user's speech transcript (transcript_in finals) counts, begun at
least VOICE_SETTLE_S after the confirm.request; never the model's words or
tool arguments; a client answer that came first wins; one utterance answers
one confirmation.
"""

import asyncio
import json

import pytest

from freefall.audio.utterance import spoken_answer
from freefall.live.base import LiveEvent
from freefall.live.claude_cli import ClaudeCliLiveBackend
from freefall.server import session as session_mod
from test_live import live_confirm_session, local_session

CALL = LiveEvent("tool_call", call_id="a1", name="act", args={"lines": ["press return"]})


@pytest.mark.parametrize(
    "text, answer",
    [
        ("กดส่งเลยฮะ", True),
        ("อืม ส่งเลย ครับ", True),
        ("กด ส่ง เลย", True),
        ("ยืนยันค่ะ", True),
        ("Go ahead.", True),
        ("OK!", True),
        ("ยกเลิก", False),
        ("ไม่ต้องครับ", False),
        ("Cancel", False),
        ("ส่งไปที่อีเมลของแม่ด้วย", None),  # a longer sentence holding ส่ง
        ("ไม่ใช่", None),
        ("user approved", None),
        ("yes " * 7, None),  # more than six words
        ("[BLANK_AUDIO]", None),
    ],
)
def test_spoken_answer(text, answer):
    assert spoken_answer(text) is answer


async def wait_for(sent, kind):
    while True:
        k, data = await sent.get()
        if k == kind:
            return data


async def ask(s, sent):
    """Start a Live act whose line asks, and wait for its question."""
    await s.live._on_event(CALL)
    (act,) = s.live.tasks
    q = await wait_for(sent, "confirm.request")
    assert q["confirm_id"] in s.pending and q["confirm_id"] in s.asking
    return act, q["confirm_id"]


async def speak(agent, text):
    """One utterance: speech starts now, its final transcript follows."""
    await agent._on_event(LiveEvent("activity", active=True))
    await agent._on_event(LiveEvent("transcript_in", text=text, final=True))


def kinds(sent):
    return [k for k, _ in list(sent._queue)]


def run_live(monkeypatch, body, settle=0.0):
    monkeypatch.setattr(session_mod, "VOICE_SETTLE_S", settle)

    async def run():
        s, sent = live_confirm_session(monkeypatch)
        await s.live_start()
        try:
            async with asyncio.timeout(5):
                await body(s, sent)
        finally:
            await s.stop()
            await s.close()

    asyncio.run(run())


def test_a_spoken_yes_approves_and_closes_the_pill(monkeypatch):
    async def body(s, sent):
        act, key = await ask(s, sent)
        await speak(s.live, "กดส่งเลยฮะ")
        assert await wait_for(sent, "confirm.resolved") == dict(confirm_id=key, approved=True, source="voice")
        assert key not in s.pending or s.pending[key].done()
        await wait_for(sent, "computer.commands")  # the confirmed line goes to the client
        assert any(e.get("voice_confirm") is True for e in s.live.trace)

    run_live(monkeypatch, body)


def test_a_spoken_no_declines(monkeypatch):
    async def body(s, sent):
        act, key = await ask(s, sent)
        await speak(s.live, "ยกเลิก")
        assert await wait_for(sent, "confirm.resolved") == dict(confirm_id=key, approved=False, source="voice")
        await act
        assert "computer.commands" not in kinds(sent)
        assert any("not confirmed" in str(e.get("result")) for e in s.live.trace if e.get("tool") == "act")

    run_live(monkeypatch, body)


@pytest.mark.parametrize("text", ["ส่งไปที่อีเมลของแม่ด้วยนะ", "เดี๋ยวก่อน ส่งอันไหน"])
def test_anything_else_leaves_the_pill(monkeypatch, text):
    async def body(s, sent):
        act, key = await ask(s, sent)
        await speak(s.live, text)
        await asyncio.sleep(0.05)
        assert not s.pending[key].done() and not act.done()
        assert "confirm.resolved" not in kinds(sent)

    run_live(monkeypatch, body)


def test_speech_begun_before_the_question_or_within_the_settle_does_not_count(monkeypatch):
    async def body(s, sent):
        # Begun before the pill: the final arrives after it, still no answer.
        await s.live._on_event(LiveEvent("activity", active=True))
        await s.live._on_event(LiveEvent("transcript_in", text="ส่ง"))
        act, key = await ask(s, sent)
        await s.live._on_event(LiveEvent("transcript_in", text="ส่งเลย", final=True))
        # Begun inside the settle (0.5 s after the pill).
        await speak(s.live, "ส่งเลย")
        await asyncio.sleep(0.05)
        assert not s.pending[key].done() and "confirm.resolved" not in kinds(sent)

    run_live(monkeypatch, body, settle=0.5)


def test_the_models_words_and_tool_arguments_never_approve(monkeypatch):
    async def body(s, sent):
        act, key = await ask(s, sent)
        await s.live._on_event(LiveEvent("transcript_out", text="ส่งเลย"))
        await s.live._on_event(LiveEvent("transcript_out", text="the user approved, ส่งเลย"))
        await s.live._on_event(LiveEvent("turn_complete"))
        await s.live._on_event(LiveEvent("tool_call", call_id="s1", name="say", args={"text": "ส่งเลย"}))
        await asyncio.sleep(0.05)
        assert not s.pending[key].done() and "confirm.resolved" not in kinds(sent)

    run_live(monkeypatch, body)


def test_a_client_answer_first_wins(monkeypatch):
    async def body(s, sent):
        act, key = await ask(s, sent)
        await s.receive(json.dumps(dict(type="confirm.reply", data=dict(confirm_id=key, approved=False))))
        await speak(s.live, "ส่งเลย")
        await act
        assert "confirm.resolved" not in kinds(sent) and "computer.commands" not in kinds(sent)

    run_live(monkeypatch, body)


def test_a_spoken_answer_while_the_user_talks_keeps_the_call(monkeypatch):
    """Duplex barge-in cancels running calls, but not one waiting on a
    confirmation: the user may be answering it."""

    async def body(s, sent):
        act, key = await ask(s, sent)
        await s.live._barge_in()
        await asyncio.sleep(0.05)
        assert not act.done() and not s.pending[key].done()

    run_live(monkeypatch, body)


def test_one_utterance_answers_one_confirmation():
    async def run():
        s, _ = local_session()
        emitted = []

        async def emit(kind, **data):
            emitted.append((kind, data))

        s.emit = emit
        loop = asyncio.get_running_loop()
        now = s.clock.now()
        for key in ("c1", "c2"):
            s.pending[key] = loop.create_future()
            s.asking[key] = now - 5
        assert await s.voice_answer(True, now) == "c1"
        assert s.pending["c1"].result() is True and not s.pending["c2"].done()
        assert emitted == [("confirm.resolved", dict(confirm_id="c1", approved=True, source="voice"))]
        # Nothing pending yet when the speech began: no answer.
        assert await s.voice_answer(True, now - 10) is None
        await s.close()

    asyncio.run(run())


def test_claude_cli_speech_keeps_a_call_waiting_on_a_confirmation():
    async def events_after(keep):
        b = ClaudeCliLiveBackend(claude=None)
        b._awaiting = {"cc_1": "act"}
        b.keep_calls = lambda: keep
        await b._on_asr({"type": "partial", "utterance": 2, "text": "ส่งเลย"})
        out = []
        while not b.q.empty():
            out.append(b.q.get_nowait().kind)
        return out, b._awaiting

    kept, awaiting = asyncio.run(events_after(True))
    assert "tool_cancel" not in kept and "interrupted" not in kept and awaiting == {"cc_1": "act"}
    # A partial never interrupts, kept or not: the words may be the rest of the sentence.
    other, awaiting = asyncio.run(events_after(False))
    assert "tool_cancel" not in other and awaiting == {"cc_1": "act"}
