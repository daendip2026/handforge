"""Tests for camera device names and the remembered camera."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hand_tracker.camera_devices import (
    RememberedCamera,
    VideoDevice,
    find_device,
    list_video_devices,
    load_remembered_camera,
    remembered_camera_file,
    save_remembered_camera,
)

WEBCAM = VideoDevice(index=0, name="Built-in Webcam", path="usb#webcam")
PHONE = VideoDevice(index=1, name="Phone (Virtual Camera)", path="swd#phone")
TWIN_A = VideoDevice(index=2, name="Twin Cam", path="usb#twin-a")
TWIN_B = VideoDevice(index=3, name="Twin Cam", path="usb#twin-b")
NO_PATH = VideoDevice(index=4, name="Virtual Camera", path="")


class TestFindDevice:
    def test_path_selects_the_device_even_when_its_index_moved(self) -> None:
        moved = VideoDevice(index=5, name=PHONE.name, path=PHONE.path)
        remembered = RememberedCamera(name=PHONE.name, path=PHONE.path)

        assert find_device([WEBCAM, TWIN_A, moved], remembered) is moved

    def test_path_decides_between_devices_with_the_same_name(self) -> None:
        remembered = RememberedCamera(name=TWIN_B.name, path=TWIN_B.path)

        assert find_device([TWIN_A, TWIN_B], remembered) is TWIN_B

    def test_name_selects_the_device_when_its_path_changed(self) -> None:
        remembered = RememberedCamera(name=WEBCAM.name, path="usb#another-port")

        assert find_device([WEBCAM, PHONE], remembered) is WEBCAM

    def test_name_selects_a_device_that_reports_no_path(self) -> None:
        remembered = RememberedCamera(name=NO_PATH.name, path="")

        assert find_device([WEBCAM, NO_PATH], remembered) is NO_PATH

    def test_a_name_shared_by_two_devices_selects_neither(self) -> None:
        remembered = RememberedCamera(name="Twin Cam", path="usb#twin-gone")

        assert find_device([TWIN_A, TWIN_B], remembered) is None

    def test_an_absent_camera_selects_nothing(self) -> None:
        remembered = RememberedCamera(name=PHONE.name, path=PHONE.path)

        assert find_device([WEBCAM, TWIN_A], remembered) is None


class TestRememberedCameraFile:
    def test_saved_camera_is_loaded_back(self, tmp_path: Path) -> None:
        file = tmp_path / "HandForge" / "camera.json"
        device = VideoDevice(index=2, name="폰 (Windows 가상 카메라)", path="swd#phone")

        save_remembered_camera(file, device)

        assert load_remembered_camera(file) == RememberedCamera(
            name="폰 (Windows 가상 카메라)", path="swd#phone"
        )

    def test_missing_file_loads_nothing(self, tmp_path: Path) -> None:
        assert load_remembered_camera(tmp_path / "camera.json") is None

    @pytest.mark.parametrize("content", ["", "not json", "[]", '{"name": "x"}'])
    def test_unreadable_content_loads_nothing(
        self, tmp_path: Path, content: str
    ) -> None:
        file = tmp_path / "camera.json"
        file.write_text(content, encoding="utf-8")

        assert load_remembered_camera(file) is None

    def test_file_is_under_local_app_data_when_it_is_set(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

        assert remembered_camera_file() == tmp_path / "HandForge" / "camera.json"


class TestListVideoDevices:
    @pytest.mark.skipif(sys.platform == "win32", reason="DirectShow is Windows-only")
    def test_lists_nothing_off_windows(self) -> None:
        assert list_video_devices() == []

    @pytest.mark.skipif(sys.platform != "win32", reason="DirectShow is Windows-only")
    def test_indices_count_up_from_zero_in_list_order(self) -> None:
        devices = list_video_devices()

        assert [device.index for device in devices] == list(range(len(devices)))
