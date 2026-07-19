"""
video_source.py

Abstracts "where frames come from" behind a single VideoSource interface,
so swapping the laptop webcam for an HD IP camera (or later a thermal
camera) is a config change, not a rewrite.

All sources expose the same three methods:
    .open()          -> bool
    .read()           -> (success: bool, frame: np.ndarray | None)
    .release()        -> None
    .get_info()        -> dict (source-specific metadata for the specs panel)
"""

from __future__ import annotations

import time
import abc
import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("video_source")


class VideoSource(abc.ABC):
    """Common interface every camera/stream implementation must follow."""

    def __init__(self, width: int = 640, height: int = 480, target_fps: int = 30):
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._is_open = False

    @abc.abstractmethod
    def open(self) -> bool:
        """Open/connect to the source. Returns True on success."""
        raise NotImplementedError

    @abc.abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Grab the next frame. Returns (success, frame_bgr)."""
        raise NotImplementedError

    @abc.abstractmethod
    def release(self) -> None:
        """Release any underlying resources (camera handle, socket, etc.)."""
        raise NotImplementedError

    def get_info(self) -> dict:
        return {
            "type": self.__class__.__name__,
            "requested_resolution": f"{self.width}x{self.height}",
            "target_fps": self.target_fps,
            "is_open": self._is_open,
        }

    @property
    def is_open(self) -> bool:
        return self._is_open


class WebcamSource(VideoSource):
    """Local laptop/USB webcam via OpenCV's VideoCapture. This is the default source."""

    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 30):
        super().__init__(width, height, target_fps)
        self.device_index = device_index
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            logger.error(f"Could not open webcam at device index {self.device_index}")
            self._is_open = False
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self._is_open = True
        logger.info(f"Webcam opened (device_index={self.device_index})")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or not self._is_open:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._is_open = False

    def get_info(self) -> dict:
        info = super().get_info()
        actual_w = actual_h = actual_fps = None
        if self._cap is not None:
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        info.update({
            "device_index": self.device_index,
            "actual_resolution": f"{actual_w}x{actual_h}" if actual_w else None,
            "actual_fps": actual_fps,
        })
        return info


class IPCameraSource(VideoSource):
    """
    Network camera source (RTSP/HTTP stream URL). This is the swap-in target
    for a future HD/5G-connected camera - accepts a stream URL + protocol
    rather than assuming a local device index.

    Note: for a future WebRTC-based camera, sub-200ms latency is achievable
    vs 500ms-1s+ for MJPEG-over-Wi-Fi with the current setup - see README
    for the latency notes. WebRTC ingestion isn't implemented here yet;
    RTSP/HTTP works today via OpenCV's FFmpeg backend.
    """

    def __init__(self, url: str, protocol: str = "rtsp", width: int = 640, height: int = 480, target_fps: int = 30):
        super().__init__(width, height, target_fps)
        self.url = url
        self.protocol = protocol
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        if self.protocol == "webrtc":
            logger.error("WebRTC ingestion is not implemented yet - use rtsp or http for now.")
            self._is_open = False
            return False

        self._cap = cv2.VideoCapture(self.url)
        if not self._cap.isOpened():
            logger.error(f"Could not open IP camera stream at {self.url}")
            self._is_open = False
            return False

        self._is_open = True
        logger.info(f"IP camera opened ({self.protocol}: {self.url})")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or not self._is_open:
            return False, None
        return self._cap.read()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._is_open = False

    def get_info(self) -> dict:
        info = super().get_info()
        info.update({"url": self.url, "protocol": self.protocol})
        return info


class ThermalSource(VideoSource):
    """
    Placeholder for a future thermal/IR camera feed.

    Same VideoSource interface as everything else, so it slots in later
    without restructuring the rest of the system. Not implemented -
    calling open()/read() raises NotImplementedError so a misconfiguration
    fails loudly instead of silently returning black frames.

    Intended detection paths once implemented (see README):
      1. Fine-tune YOLOv8 directly on a thermal-labeled dataset (thermal
         object signatures differ from RGB, so COCO-pretrained weights
         won't transfer as-is), or
      2. Sensor fusion - run RGB + thermal detection in parallel and merge
         results (e.g. heat signature in low light where RGB fails,
         confirmed identity where RGB succeeds).

    Framed as a general perception/monitoring capability (search-and-rescue,
    perimeter/security monitoring, low-light situational awareness) -
    this system is a perception layer, not a targeting system, and is not
    intended to be extended into one.
    """

    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 30):
        super().__init__(width, height, target_fps)
        self.device_index = device_index

    def open(self) -> bool:
        raise NotImplementedError(
            "ThermalSource is a stub for a future thermal/IR camera and is not implemented yet."
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        raise NotImplementedError("ThermalSource.read() is not implemented yet.")

    def release(self) -> None:
        self._is_open = False


def create_video_source(config: dict) -> VideoSource:
    """Factory: builds the configured VideoSource from a parsed config.yaml dict."""
    vs_config = config["video_source"]
    source_type = vs_config.get("type", "webcam")
    res = vs_config.get("resolution", {"width": 640, "height": 480})
    target_fps = vs_config.get("target_fps", 30)

    if source_type == "webcam":
        cfg = vs_config.get("webcam", {})
        return WebcamSource(
            device_index=cfg.get("device_index", 0),
            width=res["width"],
            height=res["height"],
            target_fps=target_fps,
        )
    elif source_type == "ip_camera":
        cfg = vs_config.get("ip_camera", {})
        return IPCameraSource(
            url=cfg.get("url", ""),
            protocol=cfg.get("protocol", "rtsp"),
            width=res["width"],
            height=res["height"],
            target_fps=target_fps,
        )
    elif source_type == "thermal":
        cfg = vs_config.get("thermal", {})
        return ThermalSource(
            device_index=cfg.get("device_index", 0),
            width=res["width"],
            height=res["height"],
            target_fps=target_fps,
        )
    else:
        raise ValueError(f"Unknown video_source.type in config.yaml: {source_type!r}")
