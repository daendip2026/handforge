"""
The camera screen: every camera that opens, with its name and live video, to pick one.
"""

from __future__ import annotations

import gc
import threading
import tkinter as tk
from collections.abc import Callable, Sequence
from typing import Final, cast

import cv2
import numpy as np
import numpy.typing as npt

from hand_tracker.camera_devices import VideoDevice

_TILE_WIDTH: Final[int] = 320  # pixels
_COLUMNS: Final[int] = 3
_REFRESH_MS: Final[int] = 66
_STOP_TIMEOUT_S: Final[float] = 5.0


class _PreviewWorker(threading.Thread):
    """Opens the devices one after another and keeps the newest frame of each."""

    def __init__(self, devices: Sequence[VideoDevice]) -> None:
        super().__init__(name="CameraScreenPreview", daemon=True)
        self._devices = devices
        self._stop_requested = threading.Event()
        # Keyed by device index. A device that has not been tried yet is absent
        # from `opened`; one that has not delivered a frame is absent from `frames`.
        self.opened: dict[int, bool] = {}
        self.frames: dict[int, npt.NDArray[np.uint8]] = {}
        self.scan_finished = threading.Event()

    def run(self) -> None:
        captures: dict[int, cv2.VideoCapture] = {}
        try:
            for device in self._devices:
                if self._stop_requested.is_set():
                    return
                capture = cv2.VideoCapture(device.index, cv2.CAP_DSHOW)
                if capture.isOpened():
                    captures[device.index] = capture
                else:
                    capture.release()
                self.opened[device.index] = device.index in captures
                self._read_each(captures)
            self.scan_finished.set()
            while not self._stop_requested.is_set():
                if not captures:
                    self._stop_requested.wait(0.1)
                self._read_each(captures)
        finally:
            for capture in captures.values():
                capture.release()

    def _read_each(self, captures: dict[int, cv2.VideoCapture]) -> None:
        for index, capture in captures.items():
            ok, bgr = capture.read()
            if ok and bgr is not None:
                self.frames[index] = cast(npt.NDArray[np.uint8], bgr)

    def stop(self) -> None:
        """Ask the thread to release every camera and wait until it has."""
        self._stop_requested.set()
        self.join(timeout=_STOP_TIMEOUT_S)


class _CameraScreen:
    def __init__(
        self,
        list_devices: Callable[[], Sequence[VideoDevice]],
        notice: str,
        mirror: bool,
        cancel: threading.Event | None,
    ) -> None:
        self._list_devices = list_devices
        self._mirror = mirror
        self._cancel = cancel
        self._chosen: VideoDevice | None = None
        self._devices: Sequence[VideoDevice] = ()
        self._worker: _PreviewWorker | None = None
        self._tiles: dict[int, tk.Button] = {}
        # Tk shows an image only while Python holds a reference to it.
        self._photos: dict[int, tk.PhotoImage] = {}

        self._root = tk.Tk()
        self._root.title("HandForge - Choose a camera")
        self._root.minsize(_TILE_WIDTH + 48, 200)
        self._root.protocol("WM_DELETE_WINDOW", self._close)

        wrap = _TILE_WIDTH * _COLUMNS
        if notice:
            tk.Label(
                self._root, text=notice, fg="#b00020", wraplength=wrap, justify="left"
            ).pack(padx=12, pady=(12, 0), anchor="w")
        tk.Label(
            self._root,
            text="Click the camera that shows you.",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(padx=12, pady=(12, 0), anchor="w")
        self._grid = tk.Frame(self._root)
        self._grid.pack(padx=6, pady=6)
        self._status = tk.Label(self._root, text="", wraplength=wrap, justify="left")
        self._status.pack(padx=12, anchor="w")
        tk.Button(self._root, text="Look for cameras again", command=self._scan).pack(
            padx=12, pady=12, anchor="w"
        )

        # Raised once so the screen is not left behind the terminal that started it.
        self._root.attributes("-topmost", True)
        self._root.after(500, lambda: self._root.attributes("-topmost", False))

        self._scan()
        self._root.after(_REFRESH_MS, self._refresh)

    def run(self) -> VideoDevice | None:
        self._root.mainloop()
        return self._chosen

    def _scan(self) -> None:
        if self._worker is not None:
            self._worker.stop()
        for tile in self._tiles.values():
            tile.destroy()
        self._tiles.clear()
        self._photos.clear()
        self._devices = tuple(self._list_devices())
        self._worker = _PreviewWorker(self._devices)
        self._worker.start()

    def _refresh(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            self._close()
            return
        worker = self._worker
        if worker is not None:
            for device in self._devices:
                frame = worker.frames.get(device.index)
                if frame is not None:
                    self._show(device, frame)
            self._status.configure(text=self._status_text(worker))
        self._root.after(_REFRESH_MS, self._refresh)

    def _show(self, device: VideoDevice, frame: npt.NDArray[np.uint8]) -> None:
        height = max(1, round(frame.shape[0] * _TILE_WIDTH / frame.shape[1]))
        small = cv2.resize(frame, (_TILE_WIDTH, height), interpolation=cv2.INTER_AREA)
        if self._mirror:
            small = cv2.flip(small, 1)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        photo = tk.PhotoImage(
            data=b"P6 %d %d 255\n" % (_TILE_WIDTH, height) + rgb.tobytes()
        )
        tile = self._tiles.get(device.index)
        if tile is None:
            tile = tk.Button(
                self._grid,
                text=device.name or f"Camera {device.index}",
                image=photo,
                compound="top",
                wraplength=_TILE_WIDTH,
                command=lambda: self._choose(device),
            )
            position = len(self._tiles)
            tile.grid(
                row=position // _COLUMNS, column=position % _COLUMNS, padx=6, pady=6
            )
            self._tiles[device.index] = tile
        else:
            tile.configure(image=photo)
        self._photos[device.index] = photo

    def _status_text(self, worker: _PreviewWorker) -> str:
        if not worker.scan_finished.is_set():
            return "Looking for cameras..."
        unopened = [
            device.name or f"Camera {device.index}"
            for device in self._devices
            if not worker.opened.get(device.index)
        ]
        if len(unopened) == len(self._devices):
            return "No camera could be opened. Connect one, then look again."
        if unopened:
            return "Could not be opened: " + ", ".join(unopened)
        return ""

    def _choose(self, device: VideoDevice) -> None:
        self._chosen = device
        self._close()

    def _close(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self._photos.clear()
        self._root.destroy()


def choose_camera(
    list_devices: Callable[[], Sequence[VideoDevice]],
    *,
    notice: str = "",
    mirror: bool = True,
    cancel: threading.Event | None = None,
) -> VideoDevice | None:
    """
    Show the camera screen and return the camera the user clicks.

    Call it from the main thread while this process holds no camera open. It
    blocks until the user clicks a camera or closes the window, and returns None
    when the window is closed or `cancel` is set. Every camera it opened is
    released before it returns. `notice` is shown above the cameras, and
    `mirror` flips the previews horizontally.
    """
    screen = _CameraScreen(list_devices, notice, mirror, cancel)
    try:
        return screen.run()
    finally:
        del screen
        # Tk aborts the process when another thread frees its objects, which a
        # later garbage collection could do. Collect them here, on Tk's thread.
        gc.collect()
