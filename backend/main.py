"""
main.py

FastAPI backend for the real-time object detection system.

Runs three concurrent things:
  1. A capture+inference loop (background thread) that pulls frames from the
     configured VideoSource, runs YOLOv8, and stores the latest annotated
     frame + stats in a thread-safe holder.
  2. An MJPEG endpoint (/video_feed) that any device on the same Wi-Fi
     hotspot/network can open directly in a browser or <img> tag.
  3. A REST + WebSocket stats/settings API for the front end.

Run with:  python main.py   (from inside backend/)
"""

from __future__ import annotations

import io
import time
import socket
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import Detector
from video_source import create_video_source

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("main")

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def get_lan_ip() -> str:
    """Best-effort guess at this machine's LAN IP (the one other devices on
    the hotspot should use), without actually sending any traffic."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


class SharedState:
    """Thread-safe holder for the latest frame + stats, shared between the
    capture loop and the FastAPI request handlers."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg_bytes: Optional[bytes] = None
        self._stats: dict = {}
        self._detections: list = []
        self._camera_error: Optional[str] = None
        self._model_error: Optional[str] = None

    def update_frame(self, jpeg_bytes: bytes, stats: dict, detections: list):
        with self._lock:
            self._jpeg_bytes = jpeg_bytes
            self._stats = stats
            self._detections = detections
            self._camera_error = None

    def set_camera_error(self, message: Optional[str]):
        with self._lock:
            self._camera_error = message

    def set_model_error(self, message: Optional[str]):
        with self._lock:
            self._model_error = message

    def get_frame(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg_bytes

    def get_stats(self) -> dict:
        with self._lock:
            stats = dict(self._stats)
            stats["camera_error"] = self._camera_error
            stats["model_error"] = self._model_error
            return stats

    def get_detections(self) -> list:
        with self._lock:
            return list(self._detections)


state = SharedState()
config = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global video_source, detector, _capture_thread
    detector = init_detector()
    video_source = create_video_source(config)

    _stop_event.clear()
    _capture_thread = threading.Thread(target=capture_loop, daemon=True)
    _capture_thread.start()

    ip = get_lan_ip()
    port = config["server"]["port"]
    print("=" * 60)
    print(" Real-Time Object Detection Server is running")
    print(f"   Local:   http://localhost:{port}")
    print(f"   Network: http://{ip}:{port}   <-- open this from any device on your hotspot/Wi-Fi")
    print("=" * 60)

    try:
        yield
    finally:
        _stop_event.set()
        if video_source is not None:
            video_source.release()


app = FastAPI(title="Real-Time Object Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

detector: Optional[Detector] = None
video_source = None
_capture_thread: Optional[threading.Thread] = None
_stop_event = threading.Event()


def init_detector() -> Optional[Detector]:
    det_cfg = config["detection"]
    try:
        return Detector(
            primary_model_path=str(BASE_DIR / det_cfg["primary_model"]),
            custom_model_path=(str(BASE_DIR / det_cfg["custom_model"]) if det_cfg.get("custom_model") else None),
            active_class_set=det_cfg.get("active_class_set", "coco"),
            confidence_threshold=det_cfg.get("confidence_threshold", 0.45),
            iou_threshold=det_cfg.get("iou_threshold", 0.45),
            device=det_cfg.get("device", "auto"),
        )
    except Exception as e:
        logger.exception("Failed to load model(s)")
        state.set_model_error(f"Model load failed: {e}")
        return None


def capture_loop():
    """Background thread: capture -> detect -> annotate -> encode -> store."""
    global video_source, detector

    jpeg_quality = config["streaming"].get("jpeg_quality", 80)
    reconnect_delay = 2.0

    while not _stop_event.is_set():
        if video_source is None or not video_source.is_open:
            ok = False
            try:
                ok = video_source.open() if video_source else False
            except NotImplementedError as e:
                state.set_camera_error(str(e))
                time.sleep(reconnect_delay)
                continue
            except Exception as e:
                ok = False

            if not ok:
                state.set_camera_error(
                    "Could not open video source. Check config.yaml (device index / URL) "
                    "and that no other app is using the camera."
                )
                time.sleep(reconnect_delay)
                continue

        success, frame = video_source.read()
        if not success or frame is None:
            state.set_camera_error("Camera read failed or disconnected - attempting to reconnect...")
            try:
                video_source.release()
            except Exception:
                pass
            time.sleep(reconnect_delay)
            continue

        if detector is None:
            # Model failed to load - still show raw frames so the UI isn't dead,
            # the error banner surfaces via /api/stats -> model_error.
            annotated = frame
            stats = {"fps": 0, "avg_inference_ms": 0, "total_detections": 0}
            detections = []
        else:
            try:
                annotated = detector.process_frame(frame)
                stats = detector.get_stats()
                detections = detector.get_last_detections()
            except Exception as e:
                logger.exception("Inference error")
                annotated = frame
                stats = {"fps": 0, "avg_inference_ms": 0, "total_detections": 0}
                detections = []

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if ok:
            state.update_frame(buf.tobytes(), stats, detections)


# -------------------------- Video stream -----------------------------------

def _mjpeg_generator():
    boundary = b"--frame"
    placeholder = None
    while True:
        jpeg = state.get_frame()
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield (
            boundary + b"\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        )
        time.sleep(1 / 60)  # cap generator loop; actual frame rate is set by the capture thread


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# -------------------------- Stats / detections API --------------------------

@app.get("/api/stats")
def get_stats():
    return JSONResponse(state.get_stats())


@app.get("/api/detections")
def get_detections():
    return JSONResponse(state.get_detections())


@app.websocket("/ws/stats")
async def ws_stats(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json({
                "stats": state.get_stats(),
                "detections": state.get_detections(),
            })
            await __import__("asyncio").sleep(0.5)
    except WebSocketDisconnect:
        pass


# -------------------------- Settings API -------------------------------------

class SettingsUpdate(BaseModel):
    confidence_threshold: Optional[float] = None
    active_class_set: Optional[str] = None  # "coco" | "custom" | "both"


@app.post("/api/settings")
def update_settings(update: SettingsUpdate):
    if detector is None:
        return JSONResponse({"error": "Detector not loaded"}, status_code=503)

    errors = []
    if update.confidence_threshold is not None:
        detector.set_confidence(update.confidence_threshold)
    if update.active_class_set is not None:
        try:
            detector.set_active_class_set(update.active_class_set)
        except ValueError as e:
            errors.append(str(e))

    if errors:
        return JSONResponse({"errors": errors}, status_code=400)
    return JSONResponse({"ok": True, "stats": detector.get_stats()})


@app.get("/api/config")
def get_config():
    """Read-only snapshot of the active config, for the settings panel
    (e.g. to pre-fill the camera-source dropdown)."""
    return JSONResponse({
        "video_source_type": config["video_source"]["type"],
        "ip_camera_url": config["video_source"]["ip_camera"]["url"],
    })


# -------------------------- Frontend (static files) --------------------------

FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=config["server"]["host"],
        port=config["server"]["port"],
        reload=False,
    )
