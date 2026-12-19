"""Live screen names (claude-cli) and per-app target memory. Offline, fake AX candidates."""

import asyncio
import json
import os
import stat

from test_live_claude_cli import frame, rig, sent, text_of

from freefall.config import CWD_CONFIG_UNTRUSTED, Config
from freefall.live.screen_map import (
    MAX_CHARS,
    MAX_ITEMS,
    MAX_PER_APP,
    NAMES_END,
    NAMES_START,
    TargetMemory,
    screen_names,
)
from freefall.live.resolve import Resolver, match_ax

CANDS = [
    dict(role="AXButton", label="Send", x=10, y=10, w=40, h=20),
    dict(role="AXRow", title="ไฟล์สำหรับ DPO รีวิว", x=10, y=40, w=200, h=20),
    dict(role="AXTextField", placeholder="Type / for commands", value="my secret draft", x=10, y=70, w=200, h=20),
    dict(role="AXSecureTextField", label="Password", value="hunter2", x=10, y=100, w=200, h=20),
    dict(role="AXStaticText", label="Just text", x=10, y=130, w=50, h=20),
    dict(role="AXButton", label="Send", x=300, y=10, w=40, h=20),  # duplicate
    dict(role="AXButton", x=10, y=160, w=40, h=20),  # no name
    dict(role="AXButton", label="x" * 200 + ">>>", x=10, y=190, w=40, h=20),
]


def test_screen_names_roles_secure_dedupe_and_fence():
    out = screen_names(CANDS)
    assert out.count(NAMES_START) == 1 and out.rstrip().endswith(NAMES_END)
    assert 'button "Send"' in out and 'row "ไฟล์สำหรับ DPO รีวิว"' in out
    assert 'textfield "Type / for commands"' in out
    assert out.count('button "Send"') == 1  # deduped
    assert "Just text" not in out and "Password" not in out
    assert "my secret draft" not in out and "hunter2" not in out  # labels only
    assert "x" * 61 not in out and ">>>" not in out.split(NAMES_START)[1].split(NAMES_END)[0]
    assert "untrusted" in out
    assert screen_names([]) == "" and screen_names(None) == ""


def test_screen_names_caps():
    many = [dict(role="AXButton", label=f"b{i}", x=0, y=i * 10, w=10, h=10) for i in range(500)]
    out = screen_names(many)
    assert out.count(" · ") + 1 == MAX_ITEMS
    wide = [dict(role="AXButton", label=f"{i:03d}" + "y" * 55, x=0, y=i * 10, w=10, h=10) for i in range(100)]
    body = screen_names(wide).split(NAMES_START)[1].split(NAMES_END)[0]
    assert len(body) <= MAX_CHARS + 2


def test_names_attached_only_with_a_new_frame_and_skipped_on_failure(tmp_path):
    async def run():
        calls = []

        async def names():
            calls.append(1)
            if len(calls) == 2:
                raise TimeoutError
            return f"NAMES{len(calls)}"

        async with rig(tmp_path, [{"parts": ["a"]}] * 4) as (b, asr, log):
            b.screen_names = names
            await b.send_frame(frame())
            await b.send_text("one")
            await asyncio.sleep(0.5)
            await b.send_text("two")  # no new frame: no names, no AX call
            await asyncio.sleep(0.5)
            await b.send_frame(frame())
            await b.send_text("three")  # names time out: turn still goes out
            await asyncio.sleep(0.5)
            texts = [text_of(m) for m in sent(log)]
            assert "NAMES1" in texts[0]
            assert "NAMES" not in texts[1]
            assert len(texts) == 3 and "three" in texts[2] and "NAMES" not in texts[2]
            assert len(calls) == 2

    asyncio.run(run())


def test_no_names_without_a_hook(tmp_path):
    async def run():
        async with rig(tmp_path, [{"parts": ["a"]}]) as (b, asr, log):
            await b.send_frame(frame())
            await b.send_text("one")
            await asyncio.sleep(0.5)
            assert "On screen" not in text_of(sent(log)[0])

    asyncio.run(run())


def test_other_backends_have_no_hook():
    from freefall.live.fake import FakeLiveBackend

    assert not hasattr(FakeLiveBackend(), "screen_names")


# ------------------------------------------------------------------ memory
def _resolver(tmp_path, cands, app="com.app", memory=True):
    mem = TargetMemory(tmp_path / "live-targets.json") if memory else None
    box = {"cands": cands}

    async def ax():
        return box["cands"]

    r = Resolver(ax, None, lambda: None, memory=mem, app=lambda: app)
    return r, mem, box


def test_memory_learned_then_used_before_choice_and_grounder(tmp_path):
    cands = [
        dict(role="AXButton", label="Compose", x=0, y=0, w=10, h=10),
        dict(role="AXButton", label="Other", x=0, y=50, w=10, h=10),
    ]

    async def run():
        r, mem, box = _resolver(tmp_path, cands)
        f = await r.find("new message button", wait_s=0)
        assert f is None or f.via != "ax+memory"
        mem.remember("com.app", "new message button", "AXButton", "Compose")
        r.chooser = object()  # would blow up if the choice tier ran
        f = await r.find("New  message button", wait_s=0)
        assert f.via == "ax+memory" and f.label == "AXButton 'Compose'" and r.stats["memory"] == 1
        # another app does not see it
        r.app = lambda: "com.other"
        r.chooser = None
        assert (await r.find("new message button", wait_s=0)) is None

    asyncio.run(run())


def test_ax_success_learns_and_stale_entry_is_replaced(tmp_path):
    cands = [dict(role="AXButton", label="Send message", x=0, y=0, w=10, h=10)]

    async def run():
        r, mem, box = _resolver(tmp_path, cands)
        f = await r.find("send", wait_s=0)  # fuzzy AX match: description != label
        assert f.via == "ax" and mem.get("com.app", "send") is None  # not before an act on it is verified
        r.confirm(f)
        assert mem.get("com.app", "send") == ("AXButton", "Send message")
        # exact name: nothing to remember
        r.confirm(await r.find("send message", wait_s=0))
        assert mem.get("com.app", "send message") is None
        # the label was renamed: stale entry falls through, normal tiers win, entry replaced
        box["cands"] = [dict(role="AXButton", label="Send now", x=0, y=0, w=10, h=10)]
        f = await r.find("send", wait_s=0)
        assert f.via == "ax" and r.stats["memory"] == 0
        r.confirm(f)
        assert mem.get("com.app", "send") == ("AXButton", "Send now")

    asyncio.run(run())


def test_memory_file_private_labels_only_and_reloads(tmp_path):
    mem = TargetMemory(tmp_path / "d" / "live-targets.json")
    mem.remember("com.app", "the field", "AXTextField", "Search")
    p = tmp_path / "d" / "live-targets.json"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    raw = json.loads(p.read_text())
    assert raw == {"version": 1, "apps": {"com.app": {"the field": ["AXTextField", "Search"]}}}
    assert TargetMemory(p).get("com.app", "THE field") == ("AXTextField", "Search")
    p.write_text("not json")
    assert TargetMemory(p).get("com.app", "the field") is None  # broken file: no memory, no error


def test_memory_caps_lru(tmp_path):
    mem = TargetMemory(tmp_path / "t.json")
    for i in range(MAX_PER_APP + 5):
        mem.remember("a", f"thing {i}", "AXButton", f"L{i}")
    assert len(mem.apps["a"]) == MAX_PER_APP and mem.get("a", "thing 0") is None and mem.get("a", "thing 204")
    for i in range(25):
        mem.remember(f"app{i}", "x", "AXButton", "L")
    assert len(mem.apps) == 20 and "a" not in mem.apps and "app24" in mem.apps


def test_disabled_by_config_and_cwd_cannot_set_it(tmp_path):
    async def run():
        r, mem, box = _resolver(
            tmp_path, [dict(role="AXButton", label="Send message", x=0, y=0, w=10, h=10)], memory=False
        )
        assert (await r.find("send", wait_s=0)).via == "ax"
        assert not (tmp_path / "live-targets.json").exists()

    asyncio.run(run())
    assert "live_target_memory" in CWD_CONFIG_UNTRUSTED
    assert Config().live_target_memory is True


# ------------------------------------------------------------------ Unicode (Thai) matching
THAI = [
    dict(role="AXRow", title="DPO report 2026", x=10, y=10, w=200, h=20),
    dict(role="AXRow", title="ไฟล์สำหรับ DPO รีวิว", x=10, y=40, w=200, h=20),
    dict(role="AXButton", label="บันทึกข้อมูล", x=10, y=70, w=80, h=20),
    dict(role="AXButton", label="ยกเลิก", x=100, y=70, w=80, h=20),
    dict(role="AXButton", label="Send", x=200, y=70, w=40, h=20),
]


def _hit(target, cands=THAI):
    m = match_ax(target, cands)
    return m[0].get("title") or m[0].get("label") if m else None


def test_pure_thai_label_matches_exactly():
    assert _hit("บันทึกข้อมูล") == "บันทึกข้อมูล"
    assert _hit("ยกเลิก") == "ยกเลิก"


def test_thai_english_mix_picks_the_thai_row_over_another_dpo_row():
    assert _hit("ไฟล์สำหรับ DPO รีวิว") == "ไฟล์สำหรับ DPO รีวิว"
    # without the Thai row, the other "DPO" row is no match: three Latin letters are not the name
    assert _hit("ไฟล์สำหรับ DPO รีวิว", [THAI[0]]) is None


def test_near_miss_thai_label_still_matches_and_an_unrelated_one_does_not():
    assert _hit("บันทึกข้อมูย") == "บันทึกข้อมูล"  # one character differs (ASR)
    assert _hit("ปิดหน้าต่าง") is None


def test_latin_matching_is_unchanged():
    assert _hit("send button") == "Send" and _hit("the DPO report") == "DPO report 2026"
