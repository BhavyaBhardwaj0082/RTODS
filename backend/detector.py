"""
detector.py

Wraps one or two YOLOv8 models (a "primary" broad-coverage model and an
optional "custom" fine-tuned model) behind a single Detector class that:
  - runs inference on a frame
  - draws bounding boxes + labels
  - tracks rolling FPS / inference-time stats
  - exposes everything the specs + detections panels need

Swapping models (e.g. COCO-pretrained yolov8n.pt -> a merged Open
Images/Objects365 model later) is a config.yaml path change - this file
doesn't need to change either way.
"""

from __future__ import annotations

import time
import logging
import hashlib
from collections import deque
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
import torch

logger = logging.getLogger("detector")

# A stable, deterministic color per class name so boxes stay visually
# consistent across frames/runs instead of flickering colors.
def _color_for_class(name: str) -> tuple:
    h = hashlib.md5(name.encode()).hexdigest()
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


class Detector:
    def __init__(
        self,
        primary_model_path: str,
        custom_model_path: Optional[str] = None,
        active_class_set: str = "coco",
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "auto",
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.active_class_set = active_class_set  # "coco" | "custom" | "both"

        self.device = self._resolve_device(device)
        logger.info(f"Detector using device: {self.device}")

        self.primary_model_path = primary_model_path
        self.custom_model_path = custom_model_path

        logger.info(f"Loading primary model: {primary_model_path}")
        self.primary_model = YOLO(primary_model_path)

        self.custom_model = None
        if custom_model_path:
            logger.info(f"Loading custom model: {custom_model_path}")
            self.custom_model = YOLO(custom_model_path)

        # Rolling stats
        self._inference_times = deque(maxlen=60)   # seconds
        self._frame_times = deque(maxlen=60)        # for FPS
        self._start_time = time.time()
        self._total_detections = 0
        self._last_detections = []

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # -- runtime settings, adjustable live from the settings panel --------
    def set_confidence(self, value: float) -> None:
        self.confidence_threshold = max(0.01, min(1.0, value))

    def set_active_class_set(self, value: str) -> None:
        if value not in ("coco", "custom", "both"):
            raise ValueError("active_class_set must be 'coco', 'custom', or 'both'")
        if value in ("custom", "both") and self.custom_model is None:
            raise ValueError("No custom model is loaded - train one with train_custom.py first")
        self.active_class_set = value

    # -- inference ----------------------------------------------------------
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Run inference, draw annotations, update stats. Returns the annotated frame."""
        t0 = time.time()
        detections = []

        models_to_run = []
        if self.active_class_set in ("coco", "both"):
            models_to_run.append(("primary", self.primary_model))
        if self.active_class_set in ("custom", "both") and self.custom_model is not None:
            models_to_run.append(("custom", self.custom_model))

        annotated = frame.copy()

        for source_name, model in models_to_run:
            results = model.predict(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
            result = results[0]
            names = result.names

            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = names[cls_id]
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3),
                    "source": source_name,
                    "box": [x1, y1, x2, y2],
                })

                color = _color_for_class(label)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                text = f"{label} {confidence:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
                cv2.putText(
                    annotated, text, (x1 + 3, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
                )

        elapsed = time.time() - t0
        self._inference_times.append(elapsed)
        self._frame_times.append(time.time())
        self._total_detections += len(detections)
        self._last_detections = detections

        return annotated

    # -- stats for the specs / detections panels -----------------------------
    def get_stats(self) -> dict:
        avg_inference_ms = (
            sum(self._inference_times) / len(self._inference_times) * 1000
            if self._inference_times else 0.0
        )

        fps = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0:
                fps = (len(self._frame_times) - 1) / span

        class_names = set()
        if self.active_class_set in ("coco", "both"):
            class_names.update(self.primary_model.names.values())
        if self.active_class_set in ("custom", "both") and self.custom_model is not None:
            class_names.update(self.custom_model.names.values())

        return {
            "fps": round(fps, 1),
            "avg_inference_ms": round(avg_inference_ms, 1),
            "confidence_threshold": self.confidence_threshold,
            "active_class_set": self.active_class_set,
            "total_classes": len(class_names),
            "device": self.device,
            "primary_model": self.primary_model_path,
            "custom_model": self.custom_model_path,
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "total_detections": self._total_detections,
        }

    def get_last_detections(self) -> list:
        return self._last_detections
