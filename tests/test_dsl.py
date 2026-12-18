from __future__ import annotations

import pytest

from swoop.dsl import LineParser, format_action_reference, parse_line
from swoop.types import Command


class TestParseVerbs:
    def test_open(self) -> None:
        cmd = parse_line('open "Visual Studio Code"')
        assert cmd == Command(
            verb="open",
            args={"app": "Visual Studio Code"},
            raw='open "Visual Studio Code"',
        )

        assert parse_line("open Safari") == Command(
            verb="open", args={"app": "Safari"}, raw="open Safari"
        )
        assert parse_line("open") is None
        assert parse_line('open ""') is None

    def test_click_coords_and_ref(self) -> None:
        cmd = parse_line("click 480 290")
        assert cmd is not None
        assert cmd.verb == "click"
        assert cmd.args == {"x": 480.0, "y": 290.0}

        ref_cmd = parse_line("click #12")
        assert ref_cmd is not None
        assert ref_cmd.verb == "click"
        assert ref_cmd.args == {"ref": 12}

        assert parse_line("click #0") is None
        assert parse_line("click 100") is None
        assert parse_line("click the submit button") is None

    @pytest.mark.parametrize("alias", ["double", "double_click", "dblclick"])
    def test_double_aliases(self, alias: str) -> None:
        cmd = parse_line(f"{alias} 120 340")
        assert cmd is not None
        assert cmd.verb == "double"
        assert cmd.args == {"x": 120.0, "y": 340.0}

        ref_cmd = parse_line(f"{alias} #5")
        assert ref_cmd is not None
        assert ref_cmd.verb == "double"
        assert ref_cmd.args == {"ref": 5}

    @pytest.mark.parametrize("alias", ["right_click", "rclick", "right"])
    def test_right_click_aliases(self, alias: str) -> None:
        cmd = parse_line(f"{alias} 50 60")
        assert cmd is not None
        assert cmd.verb == "right_click"
        assert cmd.args == {"x": 50.0, "y": 60.0}

        ref_cmd = parse_line(f"{alias} #3")
        assert ref_cmd is not None
        assert ref_cmd.verb == "right_click"
        assert ref_cmd.args == {"ref": 3}

    @pytest.mark.parametrize("alias", ["hover", "move", "move_cursor"])
    def test_hover_aliases(self, alias: str) -> None:
        cmd = parse_line(f"{alias} 180 240")
        assert cmd is not None
        assert cmd.verb == "hover"
        assert cmd.args == {"x": 180.0, "y": 240.0}

        ref_cmd = parse_line(f"{alias} #7")
        assert ref_cmd is not None
        assert ref_cmd.verb == "hover"
        assert ref_cmd.args == {"ref": 7}

        assert parse_line(f"{alias} nowhere") is None

    def test_drag(self) -> None:
        cmd = parse_line("drag 100 200 300 400")
        assert cmd is not None
        assert cmd.verb == "drag"
        assert cmd.args == {
            "from_x": 100.0,
            "from_y": 200.0,
            "to_x": 300.0,
            "to_y": 400.0,
        }

        cmd_to = parse_line("drag 10 20 to 30 40")
        assert cmd_to is not None
        assert cmd_to.args == {
            "from_x": 10.0,
            "from_y": 20.0,
            "to_x": 30.0,
            "to_y": 40.0,
        }

        assert parse_line("drag 100 200 300") is None

    def test_scroll(self) -> None:
        cmd = parse_line("scroll down 3")
        assert cmd is not None
        assert cmd.verb == "scroll"
        assert cmd.args == {"direction": "down", "amount": 3, "x": None, "y": None}

        cmd_at = parse_line("scroll up 5 at 400 300")
        assert cmd_at is not None
        assert cmd_at.args == {
            "direction": "up",
            "amount": 5,
            "x": 400.0,
            "y": 300.0,
        }

        cmd_default_amt = parse_line("scroll left")
        assert cmd_default_amt is not None
        assert cmd_default_amt.args == {
            "direction": "left",
            "amount": 3,
            "x": None,
            "y": None,
        }

        assert parse_line("scroll diagonal 3") is None
        assert parse_line("scroll down 0") is None
        assert parse_line("scroll down 3 at 400") is None

    def test_type(self) -> None:
        cmd = parse_line('type "hello, world"')
        assert cmd is not None
        assert cmd.verb == "type"
        assert cmd.args == {"text": "hello, world"}

        escaped = parse_line(r'type "say \"hi\"\nline2"')
        assert escaped is not None
        assert escaped.args == {"text": 'say "hi"\nline2'}

        call_style = parse_line('type("a, b (c)")')
        assert call_style is not None
        assert call_style.args == {"text": "a, b (c)"}

        assert parse_line("type") is None

    def test_press_and_hotkey(self) -> None:
        cmd = parse_line("press enter")
        assert cmd is not None
        assert cmd.verb == "press"
        assert cmd.args == {"keys": ["enter"]}

        combo = parse_line("press ctrl+c")
        assert combo is not None
        assert combo.verb == "press"
        assert combo.args == {"keys": ["ctrl", "c"]}

        hk = parse_line("hotkey Ctrl+Shift+T")
        assert hk is not None
        assert hk.verb == "press"
        assert hk.args == {"keys": ["ctrl", "shift", "t"]}

        plus_key = parse_line("press ctrl++")
        assert plus_key is not None
        assert plus_key.args == {"keys": ["ctrl", "+"]}

        four_keys = parse_line("press ctrl+shift+alt+k")
        assert four_keys is not None
        assert four_keys.args == {"keys": ["ctrl", "shift", "alt", "k"]}

        assert parse_line("press") is None
        assert parse_line('press enterdone "FAIL: Navigating failed"') is None
        assert parse_line("press a+b+c+d+e") is None
        assert parse_line("press fail: reason") is None
        assert parse_line("press ctrl+wwait 1000") is None

    def test_wait_clamping_and_default(self) -> None:
        assert parse_line("wait") == Command(verb="wait", args={"ms": 500}, raw="wait")
        assert parse_line("wait 1000") == Command(
            verb="wait", args={"ms": 1000}, raw="wait 1000"
        )
        assert parse_line("wait 10") == Command(
            verb="wait", args={"ms": 100}, raw="wait 10"
        )
        assert parse_line("wait 99999") == Command(
            verb="wait", args={"ms": 5000}, raw="wait 99999"
        )
        assert parse_line("wait 1.5s") == Command(
            verb="wait", args={"ms": 1500}, raw="wait 1.5s"
        )
        assert parse_line("wait for page") is None

    def test_note_and_done(self) -> None:
        note = parse_line('note "Opened settings dialog"')
        assert note is not None
        assert note.verb == "note"
        assert note.args == {"text": "Opened settings dialog"}
        assert parse_line("note") is None

        done = parse_line('done "Saved the document"')
        assert done is not None
        assert done.verb == "done"
        assert done.args == {"text": "Saved the document"}

        done_empty = parse_line("done")
        assert done_empty is not None
        assert done_empty.verb == "done"
        assert done_empty.args == {"text": ""}


class TestLenientCleaning:
    @pytest.mark.parametrize(
        ("line", "expected_verb", "expected_args"),
        [
            ("1. click 100 200", "click", {"x": 100.0, "y": 200.0}),
            ("- click #7", "click", {"ref": 7}),
            ("* press enter", "press", {"keys": ["enter"]}),
            ("`click 10 20`", "click", {"x": 10.0, "y": 20.0}),
            ("2) `type \u201chello\u201d`", "type", {"text": "hello"}),
            ("click(100, 200)", "click", {"x": 100.0, "y": 200.0}),
            ("drag(1, 2, 3, 4)", "drag", {"from_x": 1.0, "from_y": 2.0, "to_x": 3.0, "to_y": 4.0}),
            ("open \u201cNotes\u201d", "open", {"app": "Notes"}),
            ("note \u2018all good\u2019", "note", {"text": "all good"}),
            ("CLICK 5 6", "click", {"x": 5.0, "y": 6.0}),
        ],
    )
    def test_lenient_inputs(
        self, line: str, expected_verb: str, expected_args: dict[str, object]
    ) -> None:
        cmd = parse_line(line)
        assert cmd is not None
        assert cmd.verb == expected_verb
        assert cmd.args == expected_args

    @pytest.mark.parametrize(
        "ignored",
        [
            "",
            "   ",
            "```",
            "```dsl",
            "# comment line",
            "// another comment",
            "I will now click the OK button.",
            "Here are the next steps:",
            "Note: this is prose, not a command",
        ],
    )
    def test_ignored_lines(self, ignored: str) -> None:
        assert parse_line(ignored) is None


class TestLineParserStreaming:
    def test_chunk_splits_and_flush(self) -> None:
        parser = LineParser()
        assert parser.feed("cli") == []
        assert parser.feed("ck 100 ") == []
        cmds = parser.feed("200\ntype \"hel")
        assert len(cmds) == 1
        assert cmds[0].verb == "click"
        assert cmds[0].args == {"x": 100.0, "y": 200.0}

        cmds = parser.feed('lo"\r\n# ignore me\r\ndone "ok"')
        assert len(cmds) == 1
        assert cmds[0].verb == "type"
        assert cmds[0].args == {"text": "hello"}

        flushed = parser.flush()
        assert len(flushed) == 1
        assert flushed[0].verb == "done"
        assert flushed[0].args == {"text": "ok"}

        assert parser.flush() == []

    def test_action_reference_mentions_all_verbs(self) -> None:
        ref = format_action_reference()
        for verb in (
            "open",
            "click",
            "double",
            "right_click",
            "hover",
            "drag",
            "scroll",
            "type",
            "press",
            "wait",
            "note",
            "done",
        ):
            assert verb in ref

    def test_press_preserves_comma_hotkey(self) -> None:
        cmd = parse_line("press cmd+,")
        assert cmd is not None
        assert cmd.verb == "press"
        assert cmd.args == {"keys": ["cmd", ","]}

        solo = parse_line("press ,")
        assert solo is not None
        assert solo.args == {"keys": [","]}

        fn_style = parse_line("press(cmd, l)")
        assert fn_style is not None
        assert fn_style.args == {"keys": ["cmd", "l"]}
