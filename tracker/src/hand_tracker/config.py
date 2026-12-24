"""
Runtime configuration loader for HandForge.

Loading priority (highest → lowest):
  1. Environment variables (HANDFORGE__<SECTION>__<KEY>)
  2. .env file (python-dotenv)
  3. config.yaml (custom settings source)
  4. Pydantic model field defaults

The top-level AppConfig is a frozen, singleton-like object.
Call load_config() once at process startup and pass it through dependency injection.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from hand_tracker.types import Handedness

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_CONFIG_FILE = "config.yaml"


# ---------------------------------------------------------------------------
# Base Models
# ---------------------------------------------------------------------------


class HandForgeConfigModel(BaseModel):
    """
    Base model for all configuration sections.
    Enforces immutability and strict validation (no extra fields) across all levels.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------------------
# Section models
# ---------------------------------------------------------------------------


class CameraConfig(HandForgeConfigModel):
    """Webcam capture parameters."""

    index: int = Field(
        default=0,
        ge=0,
        description="Webcam device index, used only when no camera names can be read",
    )
    width: int = Field(default=640, ge=160, le=3840)
    height: int = Field(default=480, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=120)
    disable_auto_exposure: bool = Field(default=True)
    disable_auto_focus: bool = Field(default=True)
    buffer_size: int = Field(default=1, ge=1, le=10)
    jitter_threshold_multiplier: float = Field(default=1.5, ge=1.0, le=5.0)
    backend: Literal["AUTO", "ANY", "DSHOW", "MSMF", "V4L2", "AVFOUNDATION"] = Field(
        default="AUTO",
        description="OpenCV capture backend. Keep AUTO for OS-specific defaults.",
    )
    fourcc: str = Field(
        default="MJPG",
        min_length=4,
        max_length=4,
        description="Video codec FOURCC code (e.g., MJPG, YUYV, H264)",
    )
    diagonal_fov_deg: float = Field(
        default=78.0,
        gt=0.0,
        lt=180.0,
        description=(
            "Diagonal field of view of the camera full-frame mode, from the spec "
            "sheet. Sets the pixel-to-metre scale of the hand position estimate; an "
            "error here scales the estimated depth and adds a small depth error that "
            "changes as the hand turns."
        ),
    )
    full_frame_aspect: tuple[int, int] = Field(
        default=(16, 9),
        description=(
            "Aspect ratio (w, h) of the mode the diagonal FOV refers to. A 4:3 "
            "capture mode is read as a centre crop with the same vertical extent."
        ),
    )
    mirror_preview: bool = Field(
        default=True,
        description=(
            "Mirror the debug viewer horizontally so the performer sees a mirror "
            "image. The frame given to MediaPipe is never mirrored."
        ),
    )


class MediaPipeConfig(HandForgeConfigModel):
    """MediaPipe Hands solution parameters."""

    # Must be the full HandLandmarker model (hand_landmarker.task); the lite
    # variant does not produce world_landmarks, which the downstream pipeline requires.
    model_path: str = Field(default="models/hand_landmarker.task")
    max_num_hands: int = Field(default=2, ge=1, le=2)
    min_detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    min_presence_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    min_tracking_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    warmup_frame_count: int = Field(default=5, ge=0)


class TrackerConfig(HandForgeConfigModel):
    """Tracker runtime behaviour."""

    target_fps: int = Field(default=30, ge=1, le=120)
    primary_hand: Handedness = Field(default=Handedness.BOTH)
    fps_window_size: int = Field(default=30, ge=2, le=300)


class TransportConfig(HandForgeConfigModel):
    """
    IPC transport endpoints (see system/ADR-0001 channel separation).

    Two planes over loopback: high-frequency landmark data on UDP (stale-drop)
    and lossless control signaling on TCP. The ports are a wire contract —
    data 9000 / control 9001 — not a tunable; change them only by changing
    that contract.
    """

    udp_host: str = Field(
        default="127.0.0.1", description="Data-plane (UDP) destination host"
    )
    udp_port: int = Field(
        default=9000, ge=1024, le=65535, description="Data-plane (UDP) port"
    )
    tcp_host: str = Field(default="127.0.0.1", description="Control-plane (TCP) host")
    tcp_port: int = Field(
        default=9001, ge=1024, le=65535, description="Control-plane (TCP) port"
    )


class LoggingConfig(HandForgeConfigModel):
    """Structured logging parameters."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    log_dir: str = Field(default="logs")
    filename_prefix: str = Field(default="handforge")
    max_bytes: int = Field(default=10_485_760, ge=1024)
    backup_count: int = Field(default=5, ge=0)
    max_queue_size: int = Field(default=10000, ge=1, le=100000)
    console_enabled: bool = Field(default=True)


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class AppConfig(BaseSettings):
    """
    Top-level application configuration.
    """

    model_config = SettingsConfigDict(
        env_prefix="HANDFORGE__",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
        extra="forbid",
    )

    version: str = Field(default="1.0.0")
    camera: CameraConfig = Field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = Field(default_factory=MediaPipeConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def validate_primary_hand_and_max_num_hands(self) -> AppConfig:
        """primary_hand='Both' requires max_num_hands >= 2."""
        if (
            self.tracker.primary_hand == Handedness.BOTH
            and self.mediapipe.max_num_hands < 2
        ):
            raise ValueError(
                "max_num_hands must be at least 2 when primary_hand is 'Both'."
            )

        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """
        Define the priority of configuration sources.
        Env Var > Dotenv (.env) > YAML > Default
        """
        return (
            env_settings,
            dotenv_settings,
            init_settings,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_config(config_path: str = DEFAULT_CONFIG_FILE) -> AppConfig:
    """
    Load and return the singleton AppConfig.

    Parameters
    ----------
    config_path:
        Path to the YAML config file. Defaults to ``config.yaml``.
        Can be overridden by passing a custom path.

    Returns
    -------
    AppConfig
        Frozen, validated configuration object.

    Raises
    ------
    pydantic.ValidationError
        If any value fails schema validation (range, type, cross-field rule).
    yaml.YAMLError
        If the YAML file contains syntactical errors (fail-fast rule).
    """
    path = Path(config_path)
    yaml_data: dict[str, Any] = {}

    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            parsed = yaml.safe_load(f)
            if isinstance(parsed, dict):
                yaml_data = parsed
                log.info(f"configuration loaded from {path.absolute()}")
    else:
        log.warning(
            f"configuration file NOT found at {path.absolute()}. Using defaults."
        )

    # Instantiating AppConfig with yaml_data directly as kwargs injects them as
    # init_settings, neatly bypassing any model schema pollution.
    return AppConfig(**yaml_data)
