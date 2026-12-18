import asyncio
from unittest.mock import patch

import pytest

from swoop.driver import DesktopDriver, _FallbackSDK
from swoop.types import Command, DesktopSnapshot, ElementInfo, ScreenFrame, WindowInfo


def test_open_retries_compact_system_bundle_on_macos():
    bundle = "/System/Applications/VoiceMemos.app"

    async def open_process(*argv, **kwargs):
        found = argv == ("/usr/bin/open", "-a", bundle)
        return MockOpenProcess(0 if found else 1)

    with (
        patch("swoop.driver.sys.platform", "darwin"),
        patch("swoop.driver.os.path.isdir", side_effect=lambda path: path == bundle),
        patch("swoop.driver.asyncio.create_subprocess_exec", side_effect=open_process),
    ):
        driver = DesktopDriver()
        outcome = asyncio.run(driver.execute(Command(verb="open", args={"app": "Voice Memos"})))

    assert outcome.ok
    assert outcome.detail == "opened Voice Memos"


class MockOpenProcess:
    def __init__(self, returncode):
        self.returncode = returncode

    async def communicate(self):
        return None, b"Unable to find application" if self.returncode else b""


@pytest.mark.parametrize("protected", [False, True])
def test_macos_reference_click_uses_native_ax_for_its_window(protected):
    class RawDriver:
        async def click(self, request):
            if request.position["kind"] == "ELEMENT":
                if (
                    request.target == {"kind": "WINDOW", "pid": 42, "window_id": 7}
                    and request.position["element_token"] == "s01:3"
                    and request.delivery_mode == _FallbackSDK.InputDeliveryMode.BACKGROUND
                ):
                    if protected:
                        raise RuntimeError("security_prompt_protected")
                    return {"ok": True}
                return {"ok": False, "error": "AX token needs its window and background delivery"}
            return {"ok": True}  # The coordinate fallback works but does not invoke AX.

    snapshot = DesktopSnapshot(
        frame=ScreenFrame(jpeg_bytes=b"", width=1280, height=800),
        active_window=WindowInfo(pid=42, window_id=7, app_name="Test", title="Dialog"),
        elements=[ElementInfo(ref=1, role="AXButton", name="OK", x=10, y=20, token="s01:3")],
    )
    with (
        patch("swoop.driver.sys.platform", "darwin"),
        patch("swoop.driver._load_sdk", return_value=_FallbackSDK),
    ):
        outcome = asyncio.run(
            DesktopDriver(raw_driver=RawDriver()).execute(Command(verb="click", args={"ref": 1}), snapshot)
        )

    if protected:
        assert not outcome.ok
        assert outcome.error == "security_prompt_protected"
    else:
        assert outcome.ok
        assert outcome.via == "ax"
        assert outcome.detail == "click #1 (OK)"
