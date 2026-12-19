"""Live `press enter` after clicking a field (owner report, 19 Dec 2026).

Live sent "click the address bar, type, press enter" one line at a time, a
new brain for each line. The brain that assessed `press enter` had planned
no focus, and the client's focus report cannot count within
FOCUS_REPORT_LAG_S of the `type`, so the Return always asked "the focused
element is unknown", even in Safari's address bar. Drive without a target
app has no element table either, so the click named nothing.

Now one brain runs the whole batch, and a click on an element ax.query found
for that line names it. Return in an address bar or a search field runs;
Return in a chat box or an ordinary field, and with unknown focus, asks.
Offline: the local decider, a fake client; every question is refused.
"""

import asyncio
import json

import pytest

from freefall.server import dispatch
from test_live import local_session

SAFARI_BAR = dict(
    role="AXTextField", id="WEB_BROWSER_ADDRESS_AND_SEARCH_FIELD", placeholder="Search or enter website name"
)
SEARCH = dict(role="AXSearchField", placeholder="Search mail")
CHAT = dict(role="AXTextArea", title="Message")
EMAIL = dict(role="AXTextField", title="Email")
AT = dict(x=400, y=40, w=400, h=24)  # its centre is 600, 52


def session(monkeypatch, element, mode):
    monkeypatch.setattr(dispatch, "SCRIPTED_VENDORS", set())
    s, _ = local_session()
    s.local, s.consent = False, True
    s.modes, s.mode = {"dry-run", mode}, mode
    if mode == "background":
        s.target_app, s.capture_mode = "Safari", "app"

    async def ax_query():
        return [dict(element, **AT)]

    s.ax_query = ax_query
    sent = asyncio.Queue()

    async def emit(kind, **data):
        sent.put_nowait((kind, data))

    s.emit = emit
    return s, sent


async def act(s, sent, *batches):
    """Run each batch as one Live act call; the fake client acknowledges
    every line and refuses every question. Returns (lines run, questions)."""
    ran, asked = [], []

    async def client():
        while True:
            kind, data = await sent.get()
            if kind == "computer.commands":
                for c in data["cmds"]:
                    ran.append(c["line"])
                    result = dict(results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)])
                    await s.receive(json.dumps(dict(type="computer.command.results", data=result)))
            elif kind == "confirm.request":
                asked.append(data["summary"])
                reply = dict(confirm_id=data["confirm_id"], approved=False)
                await s.receive(json.dumps(dict(type="confirm.reply", data=reply)))

    if s.live is None:
        await s.live_start()
    task = asyncio.create_task(client())
    try:
        async with asyncio.timeout(10):
            for batch in batches:
                await s.live.tool_act(batch)
    finally:
        task.cancel()
        await s.close()
    return ran, asked


def run(monkeypatch, element, *batches, mode="drive"):
    s, sent = session(monkeypatch, element, mode)
    return asyncio.run(act(s, sent, *batches))


FILL = ['click @"field"', 'type "facebook.com"', "press enter"]


@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize("element", [SAFARI_BAR, SEARCH], ids=["safari-address-bar", "search-field"])
def test_return_in_an_address_bar_or_search_field_runs(monkeypatch, element, mode):
    ran, asked = run(monkeypatch, dict(element, label="field"), FILL, mode=mode)
    assert asked == [] and ran == ["click 600 52", 'type "facebook.com"', "press enter"]


@pytest.mark.parametrize("mode", ["drive", "background"])
@pytest.mark.parametrize("element", [CHAT, EMAIL], ids=["chat-box", "form-field"])
def test_return_in_a_chat_box_or_form_field_still_asks(monkeypatch, element, mode):
    ran, asked = run(monkeypatch, dict(element, label="field"), FILL, mode=mode)
    assert len(asked) == 1 and "where Return may send" in asked[0], asked
    assert "press enter" not in ran


def test_return_with_unknown_focus_still_asks(monkeypatch):
    ran, asked = run(monkeypatch, dict(SAFARI_BAR, label="field"), ["press enter"])
    assert asked == ["press enter (the focused element is unknown)"] and ran == []


def test_the_planned_focus_ends_with_its_batch(monkeypatch):
    # The next act call is a new turn: focus may have moved since (the user
    # clicked elsewhere), so its Return asks again.
    ran, asked = run(monkeypatch, dict(SAFARI_BAR, label="field"), FILL[:2], ["press enter"])
    assert asked == ["press enter (the focused element is unknown)"] and "press enter" not in ran


def test_an_older_ref_names_no_element(monkeypatch):
    # @t1 from an earlier find may no longer be what is at its point.
    s, sent = session(monkeypatch, dict(SAFARI_BAR, label="field"), "drive")

    async def go():
        await s.live_start()
        ref = (await s.live.tool_find("field"))["ref"]
        return await act(s, sent, [f"click @{ref}", 'type "facebook.com"', "press enter"])

    ran, asked = asyncio.run(go())
    assert asked == ["press enter (the focused element is unknown)"] and "press enter" not in ran
