"""
HandForge — real-time hand tracker command line interface.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hand_tracker.camera_devices import (
    VideoDevice,
    find_device,
    list_video_devices,
    load_remembered_camera,
    remembered_camera_file,
    save_remembered_camera,
)
from hand_tracker.capture import CaptureError, WebcamCapture
from hand_tracker.config import AppConfig, CameraConfig, load_config
from hand_tracker.hand_position import HandPositionEstimator
from hand_tracker.landmark_processor import (
    LandmarkProcessor,
    full_landmark_dump,
)
from hand_tracker.logger import AsyncLoggerLifecycle, get_logger
from hand_tracker.mediapipe_tracker import MediaPipeTracker
from hand_tracker.transport.protobuf import ProtobufSerializer
from hand_tracker.transport.udp import UdpTransport
from hand_tracker.utils import console_summary
from hand_tracker.viewer import DebugViewer, ViewerRequest

if sys.platform == "win32":
    import msvcrt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Print console summary every N *processed* frames (hand detected).
SUMMARY_EVERY_N_FRAMES: Final[int] = 30  # Increased from 6 to prevent terminal flood

# Latency threshold for log warning emission.
LATENCY_WARN_MS: Final[float] = 50.0

_rich_console = Console()

# ---------------------------------------------------------------------------
# Shutdown coordination
# ---------------------------------------------------------------------------

_shutdown_event = threading.Event()


def _install_signal_handlers() -> None:
    """
    Register OS signal handlers for graceful shutdown.

    SIGINT  (Ctrl+C)    — supported on all platforms.
    SIGTERM             — registered on non-Windows only.
    SIGBREAK (Ctrl+Brk) — Windows-specific; registered when available.
    """

    def _request_shutdown(signum: int, _frame: Any) -> None:
        _shutdown_event.set()

    signal.signal(signal.SIGINT, _request_shutdown)

    if platform.system() != "Windows":
        signal.signal(signal.SIGTERM, _request_shutdown)
    else:
        # SIGBREAK is Ctrl+Break on Windows cmd / PowerShell
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _request_shutdown)


# ---------------------------------------------------------------------------
# Pipeline statistics
# ---------------------------------------------------------------------------


@dataclass
class _PipelineStats:
    """
    Accumulator for end-of-run performance metrics.
    """

    total_captured: int = 0
    total_processed: int = 0  # frames where a hand was detected
    latency_ms_min: float = float("inf")
    latency_ms_max: float = 0.0
    _latency_sum: float = field(default=0.0, repr=False)
    _latency_count: int = field(default=0, repr=False)
    _start_perf: float = field(default_factory=time.perf_counter, repr=False)

    def record_latency(self, latency_ms: float) -> None:
        if latency_ms < self.latency_ms_min:
            self.latency_ms_min = latency_ms
        if latency_ms > self.latency_ms_max:
            self.latency_ms_max = latency_ms
        self._latency_sum += latency_ms
        self._latency_count += 1

    @property
    def latency_ms_mean(self) -> float:
        if self._latency_count == 0:
            return float("nan")
        return self._latency_sum / self._latency_count

    @property
    def detection_rate_pct(self) -> float:
        if self.total_captured == 0:
            return 0.0
        return (self.total_processed / self.total_captured) * 100.0

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._start_perf

    @property
    def effective_fps(self) -> float:
        elapsed = self.elapsed_s
        if elapsed <= 0.0:
            return 0.0
        return self.total_captured / elapsed


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="handforge-tracker",
        description="HandForge  — real-time hand tracker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        metavar="PATH",
        help="Path to config.yaml (relative to cwd or absolute)",
    )
    parser.add_argument(
        "--full-dump",
        action="store_true",
        help="Print all 21 landmarks per summary frame (verbose)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override logging.level from config.yaml",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="Enable real-time OpenCV debug visualization",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Exit summary
# ---------------------------------------------------------------------------


def _print_exit_summary(stats: _PipelineStats) -> None:
    """Render a Rich table summarising the pipeline run to stdout."""
    _rich_console.print()

    table = Table(
        title="[bold cyan]HandForge — Run Summary[/bold cyan]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", justify="right")

    def _fmt_float(v: float, unit: str = "", decimals: int = 1) -> str:
        if v != v:  # NaN check
            return "—"
        return f"{v:.{decimals}f}{unit}"

    elapsed = stats.elapsed_s
    latency_ok = (
        stats.latency_ms_mean <= LATENCY_WARN_MS
        if stats.latency_ms_mean == stats.latency_ms_mean
        else True
    )
    latency_style = "" if latency_ok else "[yellow]"
    latency_end = "" if latency_ok else "[/yellow]"

    table.add_row("Elapsed time", f"{elapsed:.1f} s")
    table.add_row("Frames captured", str(stats.total_captured))
    table.add_row("Frames processed", str(stats.total_processed))
    table.add_row("Detection rate", _fmt_float(stats.detection_rate_pct, "%"))
    table.add_row("Effective FPS", _fmt_float(stats.effective_fps, " fps"))
    table.add_row(
        "Latency — mean",
        f"{latency_style}{_fmt_float(stats.latency_ms_mean, ' ms')}{latency_end}",
    )
    table.add_row("Latency — min", _fmt_float(stats.latency_ms_min, " ms"))
    table.add_row("Latency — max", _fmt_float(stats.latency_ms_max, " ms"))
    table.add_row(
        "Latency target (< 50 ms)",
        "[green]PASS[/green]" if latency_ok else "[yellow]MISS[/yellow]",
    )

    _rich_console.print(table)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Camera:
    """The camera one tracking run opens."""

    cfg: CameraConfig
    # None when the camera is `cfg.index` from the settings instead of one the
    # user picked on the camera screen.
    device: VideoDevice | None


def _camera_for(cfg: CameraConfig, device: VideoDevice) -> _Camera:
    # A device's index is its place in the DirectShow list, so it selects that
    # device only through the DirectShow backend.
    return _Camera(
        cfg.model_copy(update={"index": device.index, "backend": "DSHOW"}), device
    )


def _choose_camera(cfg: CameraConfig, notice: str) -> _Camera | None:
    """Show the camera screen and remember the pick; None when the user closes it."""
    # Imported here so the tracker starts on a Python without Tk when the screen
    # is never shown.
    from hand_tracker.camera_screen import choose_camera

    device = choose_camera(
        list_video_devices,
        notice=notice,
        mirror=cfg.mirror_preview,
        cancel=_shutdown_event,
    )
    if device is None:
        return None
    try:
        save_remembered_camera(remembered_camera_file(), device)
    except OSError as exc:
        get_logger(__name__).warning(
            "chosen camera could not be remembered", extra={"error": str(exc)}
        )
    return _camera_for(cfg, device)


def _startup_camera(cfg: CameraConfig) -> tuple[_Camera | None, bool]:
    """
    Return the camera to start with, and whether the user picked it just now.

    The camera is None when the user closes the camera screen without a pick.
    """
    devices = list_video_devices() if cfg.backend in ("AUTO", "DSHOW") else []
    if not devices:
        return _Camera(cfg, None), False

    notice = ""
    remembered = load_remembered_camera(remembered_camera_file())
    if remembered is not None:
        device = find_device(devices, remembered)
        if device is not None:
            return _camera_for(cfg, device), False
        notice = f'"{remembered.name}", the camera used last time, is not connected.'
    return _choose_camera(cfg, notice), True


def _camera_key_pressed() -> bool:
    """Return True when C was typed in the tracker's terminal since the last call."""
    pressed = False
    if sys.platform == "win32":
        after_prefix = False
        while msvcrt.kbhit():
            key = msvcrt.getch()
            if after_prefix:
                after_prefix = False
            elif key in (b"\x00", b"\xe0"):
                # Microsoft's _getch reference: a function or arrow key is read as
                # this prefix and then a scan code, which is not a typed character.
                after_prefix = True
            elif key in (b"c", b"C"):
                pressed = True
    return pressed


def _track(
    cfg: AppConfig,
    camera: _Camera,
    viewer: DebugViewer | None,
    full_dump: bool,
    stats: _PipelineStats,
    log: logging.Logger,
) -> bool:
    """
    Open the camera and track until shutdown is requested or the viewer closes.

    Returns True when the user asked for the camera screen instead.
    """
    with WebcamCapture(camera.cfg, size_is_mandatory=camera.device is None) as capture:
        # Log actual device capabilities after open
        if capture.device_info is not None:
            di = capture.device_info
            log.info(
                "camera ready",
                extra={
                    "actual_resolution": f"{di.actual_width}x{di.actual_height}",
                    "actual_fps": di.actual_fps,
                    "backend": di.backend,
                },
            )
            if di.actual_fps < cfg.tracker.target_fps:
                log.warning(
                    "device FPS below target",
                    extra={
                        "actual_fps": di.actual_fps,
                        "target_fps": cfg.tracker.target_fps,
                    },
                )

        with (
            MediaPipeTracker(cfg.mediapipe, cfg.tracker) as tracker,
            UdpTransport(cfg.transport.udp_host, cfg.transport.udp_port) as transport,
        ):
            # The estimate needs the frame size the driver actually delivers.
            estimator = (
                HandPositionEstimator.from_config(
                    capture.device_info.actual_width,
                    capture.device_info.actual_height,
                    camera.cfg,
                )
                if capture.device_info is not None
                else None
            )
            processor = LandmarkProcessor(
                window_size=cfg.tracker.fps_window_size, estimator=estimator
            )
            serializer = ProtobufSerializer()
            _rich_console.print(
                "\n[bold green]Tracker running.[/bold green] "
                "Press [bold]Ctrl+C[/bold] to stop.\n"
            )
            if camera.device is not None:
                _rich_console.print(
                    f"Camera: {escape(camera.device.name)}. "
                    "Press [bold]C[/bold] to choose another camera.\n"
                )

            for frame in capture:
                if _shutdown_event.is_set():
                    log.info("shutdown signal received")
                    break

                t_loop_start = time.perf_counter()
                stats.total_captured += 1

                result = tracker.process(frame)

                if result is None:
                    continue

                processed = processor.update(result)
                if processed.hands:
                    stats.total_processed += 1

                # Data-plane emit: every frame is sent, empty-hands frames
                # included (a valid "no hands" signal). The sent timestamp is
                # wall-clock µs; aligning it to the capture perf_counter anchor
                # is deferred. A transport failure drops the frame
                # and never stalls the loop.
                payload = serializer.serialize(processed, time.time_ns() // 1000)
                try:
                    transport.send(payload)
                except OSError as exc:
                    log.warning(
                        "frame send failed; dropping frame",
                        extra={
                            "error": str(exc),
                            "frame_index": processed.frame_index,
                        },
                    )

                latency_ms = (time.perf_counter() - t_loop_start) * 1_000.0
                stats.record_latency(latency_ms)

                if latency_ms > LATENCY_WARN_MS:
                    log.warning(
                        "pipeline latency exceeds target",
                        extra={
                            "latency_ms": round(latency_ms, 2),
                            "target_ms": LATENCY_WARN_MS,
                            "frame_index": processed.frame_index,
                        },
                    )

                if stats.total_processed % SUMMARY_EVERY_N_FRAMES == 1:
                    if full_dump:
                        print(full_landmark_dump(processed), flush=True)
                    else:
                        print(console_summary(processed), flush=True)

                request = viewer.render(frame, result) if viewer else ViewerRequest.NONE
                if request is ViewerRequest.QUIT:
                    log.info("viewer window closed or exit requested")
                    break
                if camera.device is not None and (
                    request is ViewerRequest.CAMERA_SCREEN or _camera_key_pressed()
                ):
                    log.info("camera screen requested")
                    return True

    return False


def main() -> int:
    """
    Entry point.

    Returns
    -------
    int
        0 on clean exit, 1 on unrecoverable error.
    """
    args = _parse_args()

    # Apply CLI overrides before config is loaded and cached
    if args.log_level is not None:
        os.environ["HANDFORGE__LOGGING__LEVEL"] = args.log_level

    # Validate config path early for a clear error message
    config_path = Path(args.config)
    if not config_path.exists():
        _rich_console.print(
            f"[bold red]Error:[/bold red] config file not found: {config_path.resolve()}"
        )
        return 1

    try:
        cfg = load_config(str(config_path))
    except Exception as exc:  # pydantic.ValidationError or YAML parse error
        _rich_console.print(f"[bold red]Config error:[/bold red] {exc}")
        return 1

    # Initialize async logging lifecycle
    log_lifecycle = AsyncLoggerLifecycle(cfg.logging)
    log_lifecycle.start()
    log = get_logger(__name__)

    viewer: DebugViewer | None = None

    _install_signal_handlers()

    # Log to file/logger
    log.info("HandForge tracker starting", extra={"config": str(config_path.resolve())})

    # Print a beautiful config table for the user
    from rich.table import Table

    config_table = Table(title="HandForge — Active Configuration", box=None)
    config_table.add_column("Section", style="cyan")
    config_table.add_column("Key", style="magenta")
    config_table.add_column("Value", style="green")

    config_table.add_row(
        "Camera", "Resolution", f"{cfg.camera.width}x{cfg.camera.height}"
    )
    config_table.add_row("Camera", "Target FPS", str(cfg.camera.fps))
    config_table.add_row(
        "MediaPipe", "Detection Conf", f"{cfg.mediapipe.min_detection_confidence:.2f}"
    )
    config_table.add_row(
        "MediaPipe", "Tracking Conf", f"{cfg.mediapipe.min_tracking_confidence:.2f}"
    )
    config_table.add_row(
        "MediaPipe", "Presence Conf", f"{cfg.mediapipe.min_presence_confidence:.2f}"
    )
    config_table.add_row("MediaPipe", "Model Path", cfg.mediapipe.model_path)

    _rich_console.print(config_table)
    _rich_console.print(f"[dim]Log file: {cfg.logging.log_dir}[/dim]\n")

    stats = _PipelineStats(_start_perf=time.perf_counter())
    exit_code = 0

    try:
        camera, picked_now = _startup_camera(cfg.camera)
        if camera is None:
            _rich_console.print("No camera was chosen, so the tracker stops.")
        while camera is not None:
            # The user needs the video to place a camera they have just picked.
            if viewer is None and (args.view or picked_now):
                viewer = DebugViewer(
                    mirror=cfg.camera.mirror_preview,
                    camera_key_hint=camera.device is not None,
                )
            notice = ""
            try:
                if not _track(cfg, camera, viewer, args.full_dump, stats, log):
                    break
            except CaptureError as exc:
                if camera.device is None:
                    raise
                log.error("capture device error", extra={"error": str(exc)})
                notice = f'"{camera.device.name}" could not be used: {exc}'
            if viewer:
                viewer.close()
            picked = _choose_camera(cfg.camera, notice)
            if picked is not None:
                camera, picked_now = picked, True
            elif notice:
                # The camera that failed was the only one to go back to.
                exit_code = 1
                break

    except CaptureError as exc:
        log.error("capture device error", extra={"error": str(exc)})
        _rich_console.print(f"\n[bold red]Capture error:[/bold red] {exc}")
        exit_code = 1

    except KeyboardInterrupt:
        pass

    finally:
        _print_exit_summary(stats)
        log.info(
            "tracker stopped",
            extra={
                "total_captured": stats.total_captured,
                "total_processed": stats.total_processed,
                "elapsed_s": round(stats.elapsed_s, 2),
                "effective_fps": round(stats.effective_fps, 2),
                "latency_ms_mean": round(stats.latency_ms_mean, 2)
                if stats.latency_ms_mean == stats.latency_ms_mean
                else None,
            },
        )
        if viewer:
            viewer.close()
        log_lifecycle.stop()

    return exit_code


def _get_version() -> str:
    try:
        from hand_tracker import __version__

        return __version__
    except ImportError:
        return "0.0.0+unknown"
