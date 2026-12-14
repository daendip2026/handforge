"""
Camera devices by name, and the camera the user chose.

OpenCV opens a camera by number only. This module reads the names that go with
those numbers on Windows and keeps the user's choice between runs.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hand_tracker.logger import get_logger

log = get_logger(__name__)

_CLSID_SYSTEM_DEVICE_ENUM = "{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}"
_IID_CREATE_DEV_ENUM = "{29840822-5B84-11D0-BD3B-00A0C911CE86}"
_CLSID_VIDEO_INPUT_DEVICE_CATEGORY = "{860BB310-5D01-11D0-BD3B-00A0C911CE86}"
_IID_PROPERTY_BAG = "{55272A00-42CB-11CE-8135-00AA004BB851}"

_CLSCTX_INPROC_SERVER = 1
_COINIT_APARTMENTTHREADED = 2
_VT_BSTR = 8


@dataclass(frozen=True, slots=True)
class VideoDevice:
    """One DirectShow video input device."""

    # Position in the DirectShow enumeration, which is the index cv2.CAP_DSHOW opens.
    index: int
    name: str
    path: str  # DirectShow DevicePath; empty when the device reports none


@dataclass(frozen=True, slots=True)
class RememberedCamera:
    """The identity of a chosen camera, as kept between runs."""

    name: str
    path: str


class _GUID(ctypes.Structure):
    _fields_ = (
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    )


class _VARIANT(ctypes.Structure):
    # Only a BSTR is ever read from it, so the value union is declared as two
    # pointers, which gives the structure its size on 32-bit and 64-bit Windows.
    _fields_ = (
        ("vt", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16 * 3),
        ("value", ctypes.c_void_p),
        ("unused", ctypes.c_void_p),
    )


def list_video_devices() -> list[VideoDevice]:
    """
    Return the DirectShow video input devices in enumeration order.

    The list is empty on platforms other than Windows and when the enumeration
    fails. Call it from a thread that may initialize COM.
    """
    if sys.platform != "win32":
        return []
    try:
        return _enumerate_directshow()
    except OSError as exc:
        log.warning("camera device enumeration failed", extra={"error": str(exc)})
        return []


def _enumerate_directshow() -> list[VideoDevice]:
    if sys.platform != "win32":
        return []

    ole32 = ctypes.WinDLL("ole32")
    oleaut32 = ctypes.WinDLL("oleaut32")
    pointer = ctypes.c_void_p

    def check(hresult: int, what: str) -> int:
        if hresult < 0:
            raise OSError(f"{what} failed with HRESULT 0x{hresult & 0xFFFFFFFF:08X}")
        return hresult

    def guid(text: str) -> _GUID:
        value = _GUID()
        check(
            ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(value)),
            "CLSIDFromString",
        )
        return value

    def call(
        obj: ctypes.c_void_p, slot: int, argtypes: tuple[Any, ...], *args: object
    ) -> int:
        """Call the COM method at `slot` of the object's vtable; return its HRESULT."""
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(pointer))).contents
        method = ctypes.WINFUNCTYPE(ctypes.c_long, pointer, *argtypes)(vtable[slot])
        return int(method(obj, *args))

    def release(obj: ctypes.c_void_p) -> None:
        call(obj, 2, ())  # IUnknown::Release

    def read_string(bag: ctypes.c_void_p, name: str) -> str:
        variant = _VARIANT()
        # IPropertyBag::Read
        hresult = call(
            bag,
            3,
            (ctypes.c_wchar_p, pointer, pointer),
            name,
            ctypes.byref(variant),
            None,
        )
        if hresult < 0:
            return ""
        try:
            if variant.vt == _VT_BSTR and variant.value:
                return ctypes.wstring_at(variant.value)
            return ""
        finally:
            oleaut32.VariantClear(ctypes.byref(variant))

    # A failure here means the thread already runs COM in another mode, which
    # still serves the calls below; only a successful call is paired with
    # CoUninitialize.
    com_initialized = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED) >= 0
    try:
        factory = pointer()
        check(
            ole32.CoCreateInstance(
                ctypes.byref(guid(_CLSID_SYSTEM_DEVICE_ENUM)),
                None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(guid(_IID_CREATE_DEV_ENUM)),
                ctypes.byref(factory),
            ),
            "CoCreateInstance(SystemDeviceEnum)",
        )
        try:
            monikers = pointer()
            # ICreateDevEnum::CreateClassEnumerator returns S_FALSE and no
            # enumerator when the category has no device.
            hresult = check(
                call(
                    factory,
                    3,
                    (pointer, pointer, ctypes.c_uint32),
                    ctypes.byref(guid(_CLSID_VIDEO_INPUT_DEVICE_CATEGORY)),
                    ctypes.byref(monikers),
                    0,
                ),
                "CreateClassEnumerator",
            )
            if hresult != 0 or not monikers:
                return []
            try:
                property_bag_iid = guid(_IID_PROPERTY_BAG)
                devices: list[VideoDevice] = []
                while True:
                    moniker = pointer()
                    # IEnumMoniker::Next
                    hresult = call(
                        monikers,
                        3,
                        (ctypes.c_uint32, pointer, pointer),
                        1,
                        ctypes.byref(moniker),
                        None,
                    )
                    if hresult != 0 or not moniker:
                        return devices
                    try:
                        bag = pointer()
                        # IMoniker::BindToStorage
                        hresult = call(
                            moniker,
                            9,
                            (pointer, pointer, pointer, pointer),
                            None,
                            None,
                            ctypes.byref(property_bag_iid),
                            ctypes.byref(bag),
                        )
                        name = path = ""
                        if hresult >= 0 and bag:
                            try:
                                name = read_string(bag, "FriendlyName")
                                path = read_string(bag, "DevicePath")
                            finally:
                                release(bag)
                        devices.append(VideoDevice(len(devices), name, path))
                    finally:
                        release(moniker)
            finally:
                release(monikers)
        finally:
            release(factory)
    finally:
        if com_initialized:
            ole32.CoUninitialize()


def remembered_camera_file() -> Path:
    """Return the per-user file that keeps the chosen camera between runs."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / ".config"
    return base / "HandForge" / "camera.json"


def load_remembered_camera(file: Path) -> RememberedCamera | None:
    """Return the camera kept in `file`, or None when there is none to read."""
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return RememberedCamera(name=str(data["name"]), path=str(data["path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_remembered_camera(file: Path, device: VideoDevice) -> None:
    """Keep `device` in `file` as the chosen camera. Raises OSError when it cannot."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        json.dumps(
            {"name": device.name, "path": device.path}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def find_device(
    devices: Sequence[VideoDevice], remembered: RememberedCamera
) -> VideoDevice | None:
    """
    Return the device `remembered` refers to, or None when it is absent or ambiguous.

    A device with the remembered path is that camera. Without one, the name must
    belong to exactly one device.
    """
    if remembered.path:
        for device in devices:
            if device.path == remembered.path:
                return device
    same_name = [device for device in devices if device.name == remembered.name]
    return same_name[0] if len(same_name) == 1 else None
