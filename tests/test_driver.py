from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
from types import SimpleNamespace
from typing import Any

from PIL import Image

from swoop.driver import DesktopDriver, compute_frame_diff
from swoop.types import Command, DesktopSnapshot, ElementInfo, ScreenFrame


def _make_image_bytes(
    color: tuple[int, int, int],
    *,
    size: tuple[int, int] = (128, 72),
    fmt: str = "JPEG",
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class FakeCuaDriver:
    def __init__(
        self,
        *,
        image_payload: Any = None,
        display_id: str = "display-2",
        fail_element_click: bool = False,
        fail_window_state: bool = False,
    ) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.image_payload = (
            image_payload
            if image_payload is not None
            else _make_image_bytes((30, 60, 90), fmt="PNG")
        )
        self.display_id = display_id
        self.fail_element_click = fail_element_click
        self.fail_window_state = fail_window_state

    async def start_session(self, inp: Any) -> Any:
        self.calls.append(("start_session", inp))
        return SimpleNamespace(
            state=SimpleNamespace(session="sess-42"),
            active=True,
        )

    async def end_session(self, inp: Any) -> Any:
        self.calls.append(("end_session", inp))
        return SimpleNamespace(ok=True)

    async def get_screen_size(self, inp: Any) -> Any:
        self.calls.append(("get_screen_size", inp))
        return SimpleNamespace(
            structured_json={"width": 1440, "height": 900, "scale_factor": 2.0}
        )

    async def get_cursor_position(self, inp: Any) -> Any:
        self.calls.append(("get_cursor_position", inp))
        return SimpleNamespace(structured_json={"x": 320, "y": 240})

    async def list_apps(self, inp: Any) -> Any:
        self.calls.append(("list_apps", inp))
        return SimpleNamespace(
            apps=[
                SimpleNamespace(name="Finder", pid=101),
                SimpleNamespace(name="Safari", pid=202),
            ]
        )

    async def get_desktop_state(self, inp: Any) -> Any:
        self.calls.append(("get_desktop_state", inp))
        return SimpleNamespace(
            images=[self.image_payload],
            structured_json={
                "capture_id": "cap-001",
                "display_id": self.display_id,
                "width": 1440,
                "height": 900,
                "scale_factor": 2.0,
            },
        )

    async def list_windows(self, inp: Any) -> Any:
        self.calls.append(("list_windows", inp))
        return SimpleNamespace(
            windows=[
                SimpleNamespace(
                    pid=202,
                    window_id=9001,
                    app_name="Safari",
                    title="Example Domain",
                    is_focused=True,
                ),
                SimpleNamespace(
                    pid=101,
                    window_id=9002,
                    app_name="Finder",
                    title="Desktop",
                    is_focused=False,
                ),
            ]
        )

    async def get_window_state(self, inp: Any) -> Any:
        self.calls.append(("get_window_state", inp))
        if self.fail_window_state:
            raise RuntimeError("AX permission denied")
        return SimpleNamespace(
            elements=[
                {
                    "role": "button",
                    "name": "Submit",
                    "bounds": {"x": 100, "y": 200, "width": 80, "height": 40},
                    "element_token": "tok-submit",
                },
                {
                    "role": "textfield",
                    "name": "Search",
                    "x": 500,
                    "y": 120,
                    "width": 200,
                    "height": 30,
                },
            ]
        )

    async def click(self, inp: Any) -> Any:
        self.calls.append(("click", inp))
        pos = inp.position
        is_element = (
            (isinstance(pos, dict) and pos.get("kind") == "ELEMENT")
            or hasattr(pos, "element_token")
            or "ELEMENT" in type(pos).__name__.upper()
        )
        if self.fail_element_click and is_element:
            raise RuntimeError("stale element token")
        return SimpleNamespace(structured_json={"ok": True})

    async def move_cursor(self, inp: Any) -> Any:
        self.calls.append(("move_cursor", inp))
        return SimpleNamespace(structured_json={"ok": True})

    async def drag(self, inp: Any) -> Any:
        self.calls.append(("drag", inp))
        return SimpleNamespace(structured_json={"ok": True})

    async def scroll(self, inp: Any) -> Any:
        self.calls.append(("scroll", inp))
        return SimpleNamespace(structured_json={"ok": True})

    async def type_text(self, inp: Any) -> Any:
        self.calls.append(("type_text", inp))
        return SimpleNamespace(structured_json={"ok": True})

    async def press_key(self, inp: Any) -> Any:
        self.calls.append(("press_key", inp))
        return SimpleNamespace(structured_json={"ok": True})

    async def hotkey(self, inp: Any) -> Any:
        self.calls.append(("hotkey", inp))
        return SimpleNamespace(structured_json={"ok": True})


def test_compute_frame_diff() -> None:
    black = _make_image_bytes((0, 0, 0), fmt="JPEG")
    white = _make_image_bytes((255, 255, 255), fmt="JPEG")
    gray = _make_image_bytes((128, 128, 128), fmt="JPEG")

    assert compute_frame_diff(None, black) == 1.0
    assert compute_frame_diff(black, black) == 0.0
    assert compute_frame_diff(black, white) > 0.95
    mid = compute_frame_diff(black, gray)
    assert 0.4 < mid < 0.6


def test_snapshot_png_to_jpeg_and_elements() -> None:
    async def _run() -> None:
        png_bytes = _make_image_bytes((12, 120, 240), fmt="PNG")
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        fake = FakeCuaDriver(image_payload=b64_png, display_id="disp-main")
        driver = DesktopDriver(fake)
        await driver.start()
        snap = await driver.snapshot()
        await driver.close()

        assert snap.frame.jpeg_bytes.startswith(b"\xff\xd8\xff")
        assert snap.frame.width == 1440
        assert snap.frame.height == 900
        assert snap.frame.scale_factor == 2.0
        assert snap.frame.capture_id == "cap-001"

        assert snap.active_window is not None
        assert snap.active_window.app_name == "Safari"
        assert len(snap.windows) == 2

        assert len(snap.elements) == 2
        el1, el2 = snap.elements
        assert el1.ref == 1
        assert el1.name == "Submit"
        assert el1.x == 140.0
        assert el1.y == 220.0
        assert el1.token == "tok-submit"
        assert el2.ref == 2
        assert el2.x == 500.0
        assert el2.y == 120.0
        assert el2.token is None

        call_names = [name for name, _ in fake.calls]
        assert "start_session" in call_names
        assert "end_session" in call_names

    asyncio.run(_run())


def test_snapshot_uses_screenshot_coord_space_and_scales_elements() -> None:
    async def _run() -> None:
        class ScaledFakeCuaDriver(FakeCuaDriver):
            async def get_desktop_state(self, inp: Any) -> Any:
                self.calls.append(("get_desktop_state", inp))
                return SimpleNamespace(
                    images=[self.image_payload],
                    structured_json={
                        "capture_id": "cap-scaled",
                        "display_id": self.display_id,
                        "screen_width": 3456,
                        "screen_height": 2168,
                        "screenshot_original_width": 3456,
                        "screenshot_original_height": 2168,
                        "screenshot_width": 1280,
                        "screenshot_height": 803,
                        "scale_factor": 2.0,
                    },
                )

            async def get_window_state(self, inp: Any) -> Any:
                self.calls.append(("get_window_state", inp))
                return SimpleNamespace(
                    elements=[
                        {
                            "role": "Edit",
                            "name": "Address and search bar",
                            "x": 1588,
                            "y": 120,
                            "width": 2700,
                            "height": 80,
                        }
                    ]
                )

        fake = ScaledFakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        snap = await driver.snapshot()
        await driver.close()

        assert snap.frame.width == 1280
        assert snap.frame.height == 803
        assert len(snap.elements) == 1
        el = snap.elements[0]
        assert abs(el.x - (1588 * 1280 / 3456)) < 0.01
        assert abs(el.y - (120 * 803 / 2168)) < 0.01
        assert abs(el.width - (2700 * 1280 / 3456)) < 0.01
        assert abs(el.height - (80 * 803 / 2168)) < 0.01

    asyncio.run(_run())


def test_snapshot_degrades_gracefully_on_ax_error() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver(fail_window_state=True)
        driver = DesktopDriver(fake)
        await driver.start()
        snap = await driver.snapshot()
        assert snap.frame.jpeg_bytes.startswith(b"\xff\xd8\xff")
        assert snap.active_window is not None
        assert snap.elements == []

    asyncio.run(_run())


def test_foreground_click_and_element_fallback() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver(display_id="disp-9", fail_element_click=True)
        driver = DesktopDriver(fake)
        await driver.start()
        snap = await driver.snapshot()

        # Direct coordinate click uses foreground mode & discovered display_id
        out_coord = await driver.execute(
            Command(verb="click", args={"x": 300.0, "y": 400.0}),
            snapshot=snap,
        )
        assert out_coord.ok is True
        assert out_coord.via == "foreground"

        click_calls = [inp for name, inp in fake.calls if name == "click"]
        assert len(click_calls) == 1
        assert "FOREGROUND" in str(click_calls[0].delivery_mode).upper()
        assert "disp-9" in str(click_calls[0].target)

        # #ref click tries ELEMENT token first, then falls back to coordinates
        out_ref = await driver.execute(
            Command(verb="click", args={"ref": 1}),
            snapshot=snap,
        )
        assert out_ref.ok is True
        assert out_ref.via == "fallback_px"

        click_calls = [inp for name, inp in fake.calls if name == "click"]
        assert len(click_calls) == 3  # 1 coord + 1 failed element + 1 fallback coord

        # When element click succeeds, via == "ax"
        fake.fail_element_click = False
        out_ax = await driver.execute(
            Command(verb="double", args={"ref": 1}),
            snapshot=snap,
        )
        assert out_ax.ok is True
        assert out_ax.via == "ax"
        last_click = [inp for name, inp in fake.calls if name == "click"][-1]
        assert last_click.count == 2

    asyncio.run(_run())


def test_click_win32_fallback_on_foreground_unavailable(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    sent: list[tuple[float, float, int, int, str, int]] = []

    class PopupBlockedDriver(FakeCuaDriver):
        async def click(self, inp: Any) -> Any:
            self.calls.append(("click", inp))
            raise RuntimeError(
                "foreground_unavailable: Windows did not activate exact target HWND 0xc205e2"
            )

    monkeypatch.setattr(driver_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        driver_mod,
        "_send_win32_mouse_click",
        lambda x, y, fw, fh, *, button="left", count=1: (
            sent.append((x, y, fw, fh, button, count)) or True
        ),
    )

    async def _run() -> None:
        fake = PopupBlockedDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        snap = await driver.snapshot()
        out = await driver.execute(
            Command(verb="right_click", args={"x": 972, "y": 216}, raw="right_click 972 216"),
            snap,
        )
        await driver.close()

        assert out.ok is True
        assert out.via == "fallback_px"
        assert "win32 SendInput" in out.detail
        assert sent == [(972.0, 216.0, 1440, 900, "right", 1)]

    asyncio.run(_run())


def test_click_win32_proactive_popup_bypass(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    sent: list[tuple[float, float, int, int, str, int]] = []
    monkeypatch.setattr(driver_mod.sys, "platform", "win32")
    monkeypatch.setattr(driver_mod, "_is_win32_non_activating_popup_at", lambda x, y, fw, fh: True)
    monkeypatch.setattr(
        driver_mod,
        "_send_win32_mouse_click",
        lambda x, y, fw, fh, *, button="left", count=1: (
            sent.append((x, y, fw, fh, button, count)) or True
        ),
    )

    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        driver._owns_driver = True
        await driver.start()
        snap = await driver.snapshot()
        out = await driver.execute(
            Command(verb="click", args={"x": 971, "y": 500}, raw="click 971 500"),
            snap,
        )
        await driver.close()

        assert out.ok is True
        assert out.via == "fallback_px"
        assert "win32 popup SendInput" in out.detail
        assert sent == [(971.0, 500.0, 1440, 900, "left", 1)]
        assert not any(name == "click" for name, _ in fake.calls)

    asyncio.run(_run())


def test_press_single_key_vs_hotkey() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()

        out_single = await driver.execute(
            Command(verb="press", args={"keys": ["enter"]})
        )
        assert out_single.ok is True

        out_chord = await driver.execute(
            Command(verb="press", args={"keys": ["cmd", "l"]})
        )
        assert out_chord.ok is True

        press_calls = [inp for name, inp in fake.calls if name == "press_key"]
        hotkey_calls = [inp for name, inp in fake.calls if name == "hotkey"]
        assert len(press_calls) == 1
        assert press_calls[0].key == "enter"
        assert len(hotkey_calls) == 1
        assert hotkey_calls[0].keys == ["cmd", "l"]

    asyncio.run(_run())


def test_drag_scroll_type_wait_and_noop() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        snap = DesktopSnapshot(
            frame=ScreenFrame(
                jpeg_bytes=_make_image_bytes((10, 10, 10)),
                width=1000,
                height=800,
            ),
            elements=[ElementInfo(ref=1, role="button", name="OK", x=50, y=60)],
        )

        out_drag = await driver.execute(
            Command(verb="drag", args={"from_x": 10, "from_y": 20, "to_x": 300, "to_y": 400}),
            snapshot=snap,
        )
        assert out_drag.ok is True

        out_scroll = await driver.execute(
            Command(verb="scroll", args={"direction": "down", "amount": 5, "x": None, "y": None}),
            snapshot=snap,
        )
        assert out_scroll.ok is True
        scroll_inp = [inp for name, inp in fake.calls if name == "scroll"][-1]
        assert scroll_inp.x == 500.0
        assert scroll_inp.y == 400.0
        assert scroll_inp.amount == 5

        out_type = await driver.execute(Command(verb="type", args={"text": "hello"}))
        assert out_type.ok is True

        out_wait = await driver.execute(Command(verb="wait", args={"ms": 10}))
        assert out_wait.ok is True
        assert out_wait.via == "noop"

        out_done = await driver.execute(Command(verb="done", args={"text": "finished"}))
        assert out_done.ok is True
        assert out_done.via == "noop"
        assert out_done.detail == "finished"

    asyncio.run(_run())


def test_smoke_info() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        info = await driver.smoke_info()

        assert info["screen_size"] == {"width": 1440, "height": 900, "scale_factor": 2.0}
        assert info["cursor_position"] == {"x": 320, "y": 240}
        assert info["apps_count"] == 2
        assert isinstance(info["platform"], str) and info["platform"]
        # Must be JSON-serializable
        assert json.loads(json.dumps(info)) == info

    asyncio.run(_run())


def test_multiline_type_splits_lines_with_enter() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()

        out = await driver.execute(
            Command(verb="type", args={"text": "Line 1\r\nLine 2\nLine 3"})
        )
        assert out.ok is True
        typed_and_pressed = [
            (name, getattr(inp, "text", getattr(inp, "key", None)))
            for name, inp in fake.calls
            if name in ("type_text", "press_key")
        ]
        assert typed_and_pressed == [
            ("type_text", "Line 1"),
            ("press_key", "enter"),
            ("type_text", "Line 2"),
            ("press_key", "enter"),
            ("type_text", "Line 3"),
        ]

    asyncio.run(_run())


def test_match_windows_app_prefers_exact_and_running(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    monkeypatch.setattr(driver_mod.os.path, "isfile", lambda p: p == edge_exe)
    _match_windows_app = driver_mod._match_windows_app
    apps = [
        SimpleNamespace(
            pid=0,
            name="Microsoft Edge Beta",
            running=False,
            bundle_id=str(edge_exe),
            launch_path=f'"{edge_exe}"',
            kind="desktop",
        ),
        SimpleNamespace(
            pid=0,
            name="Microsoft Edge",
            running=False,
            bundle_id="Microsoft.MicrosoftEdge.Stable_8wekyb3d8bbwe",
            launch_path="shell:appsFolder\\Microsoft.MicrosoftEdge.Stable_8wekyb3d8bbwe!App",
            kind="uwp",
        ),
        SimpleNamespace(
            pid=0,
            name="Microsoft Edge",
            running=False,
            bundle_id=str(edge_exe),
            launch_path=f'"{edge_exe}" --source-shortcut-location=start-menu',
            kind="desktop",
        ),
        SimpleNamespace(
            pid=15444,
            name="Windows Notepad",
            running=True,
            bundle_id="Microsoft.WindowsNotepad_8wekyb3d8bbwe",
            launch_path="shell:appsFolder\\Microsoft.WindowsNotepad_8wekyb3d8bbwe!App",
            kind="uwp",
        ),
    ]

    edge = _match_windows_app("Microsoft Edge", apps)
    assert edge is not None
    assert edge.name == "Microsoft Edge"
    assert edge.kind == "desktop"

    notepad = _match_windows_app("Notepad", apps)
    assert notepad is not None
    assert notepad.name == "Windows Notepad"
    assert notepad.pid == 15444

    assert _match_windows_app("Nonexistent App XYZ", apps) is None


def test_parse_windows_uses_win32_foreground_hwnd(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    monkeypatch.setattr(driver_mod.sys, "platform", "win32")
    monkeypatch.setattr(driver_mod, "_get_win32_foreground_hwnd", lambda: 202)
    raw = SimpleNamespace(
        windows=[
            SimpleNamespace(pid=10, window_id=101, app_name="Notepad.exe", title="PopupHost"),
            SimpleNamespace(pid=10, window_id=202, app_name="Notepad.exe", title="Untitled - Notepad"),
        ]
    )
    wins, focused = driver_mod._parse_windows(raw, {})
    assert len(wins) == 2
    assert focused is not None
    assert focused.window_id == 202
    assert focused.title == "Untitled - Notepad"


def test_win32_long_multiline_type_uses_clipboard_paste(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        driver._owns_driver = True

        pasted: list[str] = []
        monkeypatch.setattr(driver_mod.sys, "platform", "win32")
        monkeypatch.setattr(
            driver_mod,
            "_set_win32_clipboard_text",
            lambda s: (pasted.append(s), True)[1],
        )

        out = await driver.execute(
            Command(verb="type", args={"text": "Example Domain\nA short summary line."})
        )
        assert out.ok is True
        assert pasted == ["Example Domain\r\nA short summary line."]
        hotkey_calls = [inp for name, inp in fake.calls if name == "hotkey"]
        assert len(hotkey_calls) == 1
        assert hotkey_calls[0].keys == ["ctrl", "v"]

    asyncio.run(_run())


def test_macos_long_and_unicode_type_uses_clipboard_paste(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()
        driver._owns_driver = True

        pasted: list[str] = []
        monkeypatch.setattr(driver_mod.sys, "platform", "darwin")
        monkeypatch.setattr(
            driver_mod,
            "_set_macos_clipboard_text",
            lambda s: (pasted.append(s), True)[1],
        )

        out = await driver.execute(Command(verb="type", args={"text": "马特洪人"}))
        assert out.ok is True
        assert pasted == ["马特洪人"]
        hotkey_calls = [inp for name, inp in fake.calls if name == "hotkey"]
        assert len(hotkey_calls) == 1
        assert hotkey_calls[0].keys == ["cmd", "v"]

    asyncio.run(_run())


def test_default_display_id_is_primary() -> None:
    import swoop.driver as driver_mod

    assert driver_mod._DEFAULT_DISPLAY_ID == "primary"

def test_open_windows_returns_error_when_unresolvable(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(fake)
        await driver.start()

        monkeypatch.setattr(driver_mod.sys, "platform", "win32")
        monkeypatch.setattr(driver_mod.shutil, "which", lambda _name: None)

        def _fail_startfile(_target: str) -> None:
            raise FileNotFoundError("not found")

        monkeypatch.setattr(driver_mod.os, "startfile", _fail_startfile, raising=False)
        out = await driver.execute(Command(verb="open", args={"app": "NoSuchApp_XYZ_123"}))
        assert out.ok is False
        assert out.via == "os"
        assert out.error and "NoSuchApp_XYZ_123" in out.error

    asyncio.run(_run())


def test_sync_and_async_create_and_shutdown(monkeypatch: Any) -> None:
    import swoop.driver as driver_mod

    async def _run() -> None:
        # 1. Sync CuaDriver.create + sync shutdown (matches real cua-driver==0.73.7)
        sync_fake = FakeCuaDriver()
        shutdown_called = False

        def _sync_shutdown() -> None:
            nonlocal shutdown_called
            shutdown_called = True

        sync_fake.shutdown = _sync_shutdown  # type: ignore[attr-defined]

        class _SyncSdk(driver_mod._FallbackSDK):
            class CuaDriver:
                @staticmethod
                def create(*, embedded: bool = True) -> Any:
                    assert embedded is True
                    return sync_fake

        monkeypatch.setattr(driver_mod, "_load_sdk", lambda: _SyncSdk)
        d1 = DesktopDriver()
        await d1.start()
        await d1.close()
        assert shutdown_called is True

        # 2. Async CuaDriver.create + async shutdown
        async_fake = FakeCuaDriver()
        async_shutdown_called = False

        async def _async_shutdown() -> None:
            nonlocal async_shutdown_called
            async_shutdown_called = True

        async_fake.shutdown = _async_shutdown  # type: ignore[attr-defined]

        class _AsyncSdk(driver_mod._FallbackSDK):
            class CuaDriver:
                @staticmethod
                async def create(*, embedded: bool = True) -> Any:
                    assert embedded is True
                    return async_fake

        monkeypatch.setattr(driver_mod, "_load_sdk", lambda: _AsyncSdk)
        d2 = DesktopDriver()
        await d2.start()
        await d2.close()
        assert async_shutdown_called is True

    asyncio.run(_run())


def test_hover_coords_ref_and_errors() -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        driver = DesktopDriver(raw_driver=fake)
        await driver.start()

        snap = await driver.snapshot()
        # hover by coordinates
        res_xy = await driver.execute(
            Command(verb="hover", args={"x": 320.0, "y": 180.0}, raw="hover 320 180"),
            snap,
        )
        assert res_xy.ok is True
        assert res_xy.via == "foreground"
        assert "hover at (320, 180)" in res_xy.detail

        # hover by element ref
        res_ref = await driver.execute(
            Command(verb="hover", args={"ref": 1}, raw="hover #1"),
            snap,
        )
        assert res_ref.ok is True
        assert "hover #1 at" in res_ref.detail
        move_calls = [inp for name, inp in fake.calls if name == "move_cursor"]
        assert len(move_calls) == 2
        assert (move_calls[0].x, move_calls[0].y) == (320.0, 180.0)
        assert (move_calls[1].x, move_calls[1].y) == (
            float(snap.elements[0].x),
            float(snap.elements[0].y),
        )

        # missing snapshot
        res_no_snap = await driver.execute(
            Command(verb="hover", args={"ref": 1}, raw="hover #1"),
            None,
        )
        assert res_no_snap.ok is False
        assert "no snapshot" in (res_no_snap.error or "")

        # unknown ref
        res_bad_ref = await driver.execute(
            Command(verb="hover", args={"ref": 999}, raw="hover #999"),
            snap,
        )
        assert res_bad_ref.ok is False
        assert "#999 not found" in (res_bad_ref.error or "")

    asyncio.run(_run())


def test_open_uses_custom_app_launcher_and_falls_back(monkeypatch: Any) -> None:
    async def _run() -> None:
        fake = FakeCuaDriver()
        launched: list[str] = []

        def _launcher(app: str) -> bool:
            launched.append(app)
            return "edge" in app.lower()

        driver = DesktopDriver(raw_driver=fake, app_launcher=_launcher)
        await driver.start()

        # Handled by custom app_launcher
        res_edge = await driver.execute(
            Command(verb="open", args={"app": "Microsoft Edge Canary"}, raw='open "Microsoft Edge Canary"'),
        )
        assert res_edge.ok is True
        assert res_edge.via == "os"
        assert res_edge.detail == "opened Microsoft Edge Canary"
        assert launched == ["Microsoft Edge Canary"]

        # Unhandled by custom app_launcher -> falls through to OS launcher
        import swoop.driver as driver_mod

        fallback_argv: list[tuple[Any, ...]] = []

        class _FakeProc:
            returncode = 0

            async def communicate(self) -> tuple[bytes, bytes]:
                return b"", b""

        async def _fake_exec(*argv: Any, **kwargs: Any) -> _FakeProc:
            fallback_argv.append(argv)
            return _FakeProc()

        monkeypatch.setattr(driver_mod.sys, "platform", "darwin")
        monkeypatch.setattr(driver_mod.asyncio, "create_subprocess_exec", _fake_exec)

        res_other = await driver.execute(
            Command(verb="open", args={"app": "Finder"}, raw='open "Finder"'),
        )
        assert res_other.ok is True
        assert res_other.detail == "opened Finder"
        assert launched == ["Microsoft Edge Canary", "Finder"]
        assert fallback_argv == [("/usr/bin/open", "-a", "Finder")]
    asyncio.run(_run())
