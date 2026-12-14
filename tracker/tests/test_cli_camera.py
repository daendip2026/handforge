"""Tests for which camera the tracker starts with."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from hand_tracker import cli
from hand_tracker.camera_devices import VideoDevice, save_remembered_camera
from hand_tracker.config import CameraConfig

WEBCAM = VideoDevice(index=0, name="Built-in Webcam", path="usb#webcam")
PHONE = VideoDevice(index=1, name="Phone (Virtual Camera)", path="swd#phone")


class _Screen:
    """Stands in for the camera screen: keeps each notice and picks `pick`."""

    def __init__(self, pick: VideoDevice | None) -> None:
        self._pick = pick
        self.notices: list[str] = []

    def __call__(self, cfg: CameraConfig, notice: str) -> cli._Camera | None:
        self.notices.append(notice)
        return None if self._pick is None else cli._camera_for(cfg, self._pick)


@pytest.fixture
def remembered_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "camera.json"
    monkeypatch.setattr(cli, "remembered_camera_file", lambda: file)
    return file


def _stub(
    monkeypatch: pytest.MonkeyPatch,
    devices: Sequence[VideoDevice],
    pick: VideoDevice | None = None,
) -> _Screen:
    screen = _Screen(pick)
    monkeypatch.setattr(cli, "list_video_devices", lambda: list(devices))
    monkeypatch.setattr(cli, "_choose_camera", screen)
    return screen


class TestStartupCamera:
    def test_remembered_camera_starts_without_the_camera_screen(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        save_remembered_camera(remembered_file, PHONE)
        moved = VideoDevice(index=2, name=PHONE.name, path=PHONE.path)
        screen = _stub(monkeypatch, [WEBCAM, moved])

        camera, picked_now = cli._startup_camera(CameraConfig())

        assert camera is not None
        assert camera.device == moved
        assert (camera.cfg.index, camera.cfg.backend) == (2, "DSHOW")
        assert not picked_now
        assert screen.notices == []

    def test_first_run_shows_the_camera_screen(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        screen = _stub(monkeypatch, [WEBCAM, PHONE], pick=PHONE)

        camera, picked_now = cli._startup_camera(CameraConfig())

        assert camera is not None
        assert camera.device == PHONE
        assert picked_now
        assert screen.notices == [""]

    def test_missing_remembered_camera_is_named_on_the_camera_screen(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        save_remembered_camera(remembered_file, PHONE)
        screen = _stub(monkeypatch, [WEBCAM], pick=WEBCAM)

        camera, _ = cli._startup_camera(CameraConfig())

        assert camera is not None
        assert camera.device == WEBCAM
        assert len(screen.notices) == 1
        assert PHONE.name in screen.notices[0]

    def test_closing_the_camera_screen_gives_no_camera(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        _stub(monkeypatch, [WEBCAM, PHONE], pick=None)

        camera, _ = cli._startup_camera(CameraConfig())

        assert camera is None

    def test_without_device_names_the_configured_index_is_used(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        save_remembered_camera(remembered_file, PHONE)
        screen = _stub(monkeypatch, [])
        cfg = CameraConfig(index=3)

        camera, picked_now = cli._startup_camera(cfg)

        assert camera == cli._Camera(cfg, None)
        assert not picked_now
        assert screen.notices == []

    def test_backend_without_device_names_uses_the_configured_index(
        self, monkeypatch: pytest.MonkeyPatch, remembered_file: Path
    ) -> None:
        screen = _stub(monkeypatch, [WEBCAM, PHONE], pick=PHONE)
        cfg = CameraConfig(backend="MSMF")

        camera, _ = cli._startup_camera(cfg)

        assert camera == cli._Camera(cfg, None)
        assert screen.notices == []
