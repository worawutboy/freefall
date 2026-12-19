"""Live act results: a real postcondition after the act (`expect`), the
planner's checks on the Live checker, a user takeover in the middle of a
batch, target memory that learns only verified hits, and the mode the model
is told. Offline: fake session, fake backend, fake decider, synthetic frames."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.config import Config
from freefall.decide.base import Answer
from freefall.live.agent import MODE_LINES, SEARCH, LIVE_PROMPT, LiveAgent, TOOLS, mode_line, opened_app
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.live.resolve import Resolver
from freefall.live.screen_map import TargetMemory
from freefall.server.session import MODES, Session
from freefall.types import Frame


class Checker:
    """A Live checker that answers every predicate with `p` (None: no answer; "hang": never)."""

    def __init__(self, p=0.9, name="fake-checker"):
        self.p, self.name, self.asked = p, name, []

    async def decide(self, questions, text="", images=()):
        self.asked.append((questions[0].instructions, text, list(images)))
        if self.p == "hang":
            await asyncio.sleep(60)
        return [Answer(name=questions[0].name, kind="predicate", probability=self.p)]


class CliLikeBackend(FakeLiveBackend):
    """A backend that takes the settled frame for its results turn (claude-cli does)."""

    results_frame = True

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def send_frame(self, frame, note=""):
        self.frames.append(frame)
        return True


def rig(*, screen="changes", checker=None, backend=None, state=None, resolver=None, block_at=None):
    """An agent on a fake session. `screen`: "changes" (a new frame after each
    line), "stale" (a frame captured before the line), "still" (no new frame)."""
    ring, clock = FrameRing(), SessionClock()
    ring.push(Frame(b"old", 10, 10, clock.now()))
    ran: list[str] = []
    gate = asyncio.Event()

    async def live_act(lines, at=None):
        ran.append(lines[0])
        if block_at is not None and len(ran) == block_at:
            await gate.wait()
        if screen == "changes":
            ring.push(Frame(b"new", 10, 10, clock.now() + 0.01))
        elif screen == "stale":
            ring.push(Frame(b"stale", 10, 10, clock.now() - 5))
        return [f"{lines[0]} (ok)"]

    @contextmanager
    def live_turn():
        yield True

    s = SimpleNamespace(
        ring=ring, clock=clock, mode="drive", state=state or {}, live_act=live_act, live_turn=live_turn, asking={}
    )
    agent = LiveAgent(s, backend or CliLikeBackend(), resolver, checker)
    agent.settle_s = 0.6
    if resolver is None:
        agent._resolve_line = AsyncMock(side_effect=lambda line: (line, None))
    return agent, s, ran


# ------------------------------------------------------------------ 1. result check after act
def test_expect_on_a_changed_screen_is_verified_by_the_checker_and_the_frame_goes_to_the_results_turn():
    async def run():
        checker = Checker(0.9)
        agent, s, _ = rig(checker=checker)
        r = await agent.tool_act(["press cmd+t"], expect="a new empty tab is open")
        return r, agent, checker

    r, agent, checker = asyncio.run(run())
    assert r["ok"] and r["screen_changed"] is True and r["verified"] is True and r["verified_p"] == 0.9
    assert agent.backend.frames and agent.backend.frames[-1].jpeg == b"new"  # the settled frame
    instructions, _, images = checker.asked[0]
    assert "a new empty tab is open" in instructions and images[0].jpeg == b"new"


@pytest.mark.parametrize("screen", ["still", "stale"])
def test_no_new_frame_or_one_captured_before_the_act_is_no_change_and_not_verified(screen):
    async def run():
        checker = Checker(0.9)
        agent, s, _ = rig(screen=screen, checker=checker)
        return await agent.tool_act(["press cmd+t"], expect="a new tab"), checker

    r, checker = asyncio.run(run())
    assert r["screen_changed"] is False and r["verified"] is None and "verified_p" not in r
    assert not checker.asked  # nothing to judge: never true by default


def test_wrong_focus_is_verified_false():
    async def run():
        agent, s, _ = rig(checker=Checker(0.1))
        return await agent.tool_act(['type "hi"'], expect="the message box holds hi")

    r = asyncio.run(run())
    assert r["ok"] and r["verified"] is False and r["verified_p"] == 0.1


@pytest.mark.parametrize("checker", [Checker(0.5), Checker(None), Checker(0.9, name="local"), None])
def test_unsure_missing_or_heuristic_answers_leave_verified_null(checker):
    async def run():
        agent, s, _ = rig(checker=checker)
        return await agent.tool_act(["press cmd+t"], expect="a new tab")

    r = asyncio.run(run())
    assert r["screen_changed"] is True and r["verified"] is None


def test_a_checker_timeout_leaves_verified_null(monkeypatch):
    monkeypatch.setattr("freefall.live.agent.VERIFY_TIMEOUT_S", 0.05)

    async def run():
        agent, s, _ = rig(checker=Checker("hang"))
        return await agent.tool_act(["press cmd+t"], expect="a new tab")

    assert asyncio.run(run())["verified"] is None


def test_without_expect_verified_is_null_and_a_realtime_model_skips_the_wait():
    async def run():
        cli, _, _ = rig(checker=Checker(0.9))
        a = await cli.tool_act(["press cmd+t"])
        rt, _, _ = rig(checker=Checker(0.9), backend=FakeLiveBackend())
        b = await rt.tool_act(["press cmd+t"])
        c = await rt.tool_act(["wait 10"])  # nothing mutating: no result check at all
        return a, b, c

    a, b, c = asyncio.run(run())
    assert a["verified"] is None and a["screen_changed"] is True
    assert b == {"ok": True, "done": ["press cmd+t (ok)"], "verified": None}
    assert c == {"ok": True, "done": ["wait 10 (ok)"]}


def test_open_app_is_verified_by_the_frontmost_app_without_a_model_call():
    async def run():
        checker = Checker(0.1)
        agent, s, _ = rig(checker=checker, state={"frontmost_app": "Safari"})
        r = await agent.tool_act(['open "Safari"'], expect="Safari is the frontmost app")
        s.state["frontmost_app"] = "Finder"
        other = await agent.tool_act(['open "Safari"'], expect="Safari is the frontmost app")
        return r, other, checker

    r, other, checker = asyncio.run(run())
    assert r["verified"] is True and r["verified_by"] == "frontmost app" and len(checker.asked) == 1
    assert other["verified"] is False  # Finder in front: the checker was asked and said no
    assert opened_app(['open "Safari"']) == "Safari"
    assert opened_app(['open "https://x.com"']) is None and opened_app(['open "Safari"', "press cmd+t"]) is None


def test_the_act_tool_and_the_prompt_carry_expect():
    act = next(t for t in TOOLS if t.name == "act")
    assert "expect" in act.parameters["properties"] and act.parameters["required"] == ["lines"]
    assert "Never say a step is done unless verified is true" in LIVE_PROMPT
    assert "try another way, not the same call" in LIVE_PROMPT


# ------------------------------------------------------------------ 7. target memory
def _memory_rig(tmp_path, screen, p):
    mem = TargetMemory(tmp_path / "live-targets.json")
    cands = [dict(role="AXButton", label="Send message", x=0, y=0, w=10, h=10)]

    async def ax():
        return cands

    agent, s, ran = rig(screen=screen, checker=Checker(p), resolver=None)
    agent.resolver = Resolver(ax, None, s.ring.newest, memory=mem, app=lambda: "com.app")
    agent._resolve_line = LiveAgent._resolve_line.__get__(agent)
    agent.refs = {}
    return agent, mem


@pytest.mark.parametrize(
    ("screen", "p", "learned"), [("changes", 0.9, True), ("still", 0.9, False), ("changes", 0.1, False)]
)
def test_a_found_target_is_remembered_only_after_a_verified_act(tmp_path, screen, p, learned):
    async def run():
        agent, mem = _memory_rig(tmp_path, screen, p)
        await agent.tool_act(['click @"send"'], expect="the message shows in the thread")
        return mem.get("com.app", "send")

    assert (asyncio.run(run()) == ("AXButton", "Send message")) is learned


# ------------------------------------------------------------------ 4. user takeover during an act
def test_a_user_takeover_stops_the_batch_and_says_what_ran():
    async def run():
        agent, s, ran = rig(block_at=2)
        ev = LiveEvent("tool_call", call_id="c1", name="act", args={"lines": ["press tab", "press tab", 'type "x"']})
        await agent._on_event(ev)
        while len(ran) < 2:
            await asyncio.sleep(0.01)
        agent.user_took_over("user-input", ["shift", "mouse_left"])  # what Session does on computer.input.nack
        await asyncio.gather(*agent.cancel_tools(), return_exceptions=True)
        return agent.backend.results, ran

    results, ran = asyncio.run(run())
    assert ran == ["press tab", "press tab"]  # the third line never ran
    name, r = results[-1]
    assert name == "act" and r["ok"] is False and r["interrupted_by_user"] is True
    assert r["error"] == "stopped: the user took over the mouse or keyboard"
    assert r["done"] == ["press tab (ok)"] and r["released"] == ["shift", "mouse_left"]


def test_session_nack_marks_the_live_takeover_before_stopping(monkeypatch):
    async def run():
        s = Session(Config(provider="fake:scripted", decider="local", grounder="", live_provider="fake:fixture"))
        seen = []
        s.live = SimpleNamespace(user_took_over=lambda scope, released: seen.append((scope, released)))
        s.stop = AsyncMock()
        s.live_stop = AsyncMock()
        nack = {"scope": "user-input", "cmd_ids": [], "released": ["shift"]}
        await s.receive(json.dumps({"type": "computer.input.nack", "data": nack}))
        return seen, s.stop

    seen, stop = asyncio.run(run())
    assert seen == [("user-input", ["shift"])] and stop.await_count == 1


# ------------------------------------------------------------------ 2. planner checks on the checker
@pytest.mark.parametrize("checker", ["", "structured:claude-cli:haiku"])
def test_the_planner_checks_with_live_checker_and_the_gate_keeps_decider(monkeypatch, checker):
    import freefall.server.session as session_mod

    monkeypatch.setattr(session_mod, "get_decider", lambda spec, cfg: SimpleNamespace(spec=spec))
    s = Session(Config(provider="fake:scripted", decider="local", grounder="", live_checker=checker))
    b = s.brain()
    assert b.gate.decider.spec == "local"
    assert b.decider.spec == (checker or "local")
    if not checker:
        assert b.decider is b.gate.decider  # unset: today's single decider
    assert s.brain(decider="local").decider.spec == "local"  # an explicit decider is used for both


def test_egress_allowed_deciders_have_no_empty_entry():
    from freefall.safety.egress import configured

    assert "" not in configured("decider", Config(decider="local"))
    assert configured("decider", Config(decider="local", live_checker="x:y"))[:2] == ["local", "x:y"]


# ------------------------------------------------------------------ 10. the mode the model is told
def test_every_mode_has_a_text_and_private_drive_refuses_spotlight():
    assert all(m in MODE_LINES for m in MODES)
    drive, private = mode_line("drive"), mode_line("drive", private_drive=True)
    assert SEARCH in drive and "Private Drive" not in drive
    assert private.startswith("Current mode: Private Drive") and "refused" in private and SEARCH not in private
    assert 'open "Name"' in private
    assert mode_line("background", private_drive=True) == mode_line("background")


def test_private_drive_is_the_effective_session_state():
    s = Session(Config(provider="fake:scripted", decider="local"))
    s.mode, s.capture_mode, s.target_app = "drive", "app", "Notes"
    assert s.private_drive and s.brain().cfg.private_drive
    s.target_app = None
    assert not s.private_drive


class SilentNotes(FakeLiveBackend):
    """A backend that carries silent notes and asks the mode per CLI session (claude-cli does)."""

    def __init__(self):
        super().__init__()
        self.notes, self.mode_text, self.system = [], None, ""

    def add_note(self, text):
        self.notes.append(text)

    async def connect(self, system, tools):
        self.system = system
        await super().connect(system, tools)


def test_the_mode_stays_out_of_a_restartable_prompt_and_is_read_live():
    async def run():
        b = SilentNotes()
        s = SimpleNamespace(ring=FrameRing(), clock=SessionClock(), mode="drive", private_drive=False)
        agent = LiveAgent(s, b, None, None)
        await agent.start()
        try:
            first = b.mode_text()
            s.mode = "background"
            agent.mode_changed("background")
            s.private_drive, s.mode = True, "drive"
            agent.mode_changed("drive")
            return b, first, b.mode_text()
        finally:
            await agent.close()

    b, first, now = asyncio.run(run())
    assert "Current mode" not in b.system
    assert first.startswith("Current mode: Drive") and now.startswith("Current mode: Private Drive")
    assert [n.split(".")[0] for n in b.notes] == [
        "[Freefall note] Mode is now background",
        "[Freefall note] Mode is now drive",
    ]
    assert "Private Drive" in b.notes[-1]


def test_a_realtime_model_gets_the_mode_in_its_prompt_and_no_standalone_turn_on_change():
    async def run():
        b = FakeLiveBackend()
        b.send_text = AsyncMock()
        sys_prompts = []
        real = b.connect

        async def connect(system, tools):
            sys_prompts.append(system)
            await real(system, tools)

        b.connect = connect
        s = SimpleNamespace(ring=FrameRing(), clock=SessionClock(), mode="dry-run")
        agent = LiveAgent(s, b, None, None)
        await agent.start()
        try:
            agent.mode_changed("drive")
            await asyncio.sleep(0)
            return sys_prompts, b.send_text
        finally:
            await agent.close()

    prompts, send_text = asyncio.run(run())
    assert prompts[0].endswith(mode_line("dry-run")) and send_text.await_count == 0


def test_live_agent_needs_a_session_with_a_mode():
    s = SimpleNamespace(ring=FrameRing(), clock=SessionClock())
    with pytest.raises(AttributeError):
        asyncio.run(LiveAgent(s, FakeLiveBackend(), None, None).start())
