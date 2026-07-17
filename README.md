# Real-Time Object Detection System

A live webcam object-detection dashboard powered by **YOLOv8**. Detects standard COCO
objects out of the box, streams the annotated video over your Wi-Fi hotspot so any
device on the same network can watch it, and shows live FPS/inference/system specs
in a dark HUD-style dashboard.

Runs on your laptop with **plain COCO-pretrained `yolov8n.pt`** — no training, no GPU
required to get started.

---

## 1. What you get

- Live webcam feed with YOLOv8 bounding boxes, viewable from your laptop **or any
  other device on the same hotspot/Wi-Fi** (phone, another laptop, etc.).
- A dashboard showing FPS, inference time, model, device (CPU/GPU), active classes,
  confidence threshold, uptime, and a live list of currently-detected objects.
- A settings panel: confidence-threshold slider, COCO/Custom/Both class-set toggle,
  and a camera-source dropdown (Webcam today, IP Camera field ready for later).
- A clean path to grow beyond COCO's 80 classes later — either by fine-tuning on your
  own custom objects (`train_custom.py`) or by building a much broader model from
  Open Images V7 + Objects365 (`prepare_dataset.py`) — without touching the app code.

---

## 2. Requirements

- **Python 3.9–3.11** (Ultralytics/PyTorch support). Check with `python --version`.
- A webcam (built-in laptop camera is fine).
- ~2 GB free disk space (PyTorch + model weights).
- No GPU needed for the default `yolov8n` model — it runs on CPU, just at a lower FPS
  than with a GPU.

---

## 3. Setup

Open this folder in VS Code, then open a terminal (`` Ctrl+` ``) and run:

```bash
cd backend
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

This installs FastAPI, OpenCV, Ultralytics (YOLOv8), and PyTorch. It can take a few
minutes the first time (PyTorch is a large download).

> **VS Code tip:** once the venv is created, VS Code will usually prompt "Select
> Python Interpreter" — pick the one inside `backend/.venv`. That gets you linting/
> autocomplete against the right environment.

---

## 4. Run it

```bash
# still inside backend/, with the venv active
python main.py
```

The **first run downloads `yolov8n.pt`** (~6 MB) automatically — this is the
standard COCO-pretrained YOLOv8 nano model, so detection works immediately with
zero training.

You'll see something like:

```
============================================================
 Real-Time Object Detection Server is running
   Local:   http://localhost:8000
   Network: http://192.168.1.23:8000   <-- open this from any device on your hotspot/Wi-Fi
============================================================
```

- Open **`http://localhost:8000`** in a browser on the same laptop, or
- Open the **`Network` URL** from your phone or another laptop connected to the same
  Wi-Fi hotspot.

Press `Ctrl+C` in the terminal to stop the server.

### Finding your hotspot IP manually

If the printed `Network` address doesn't work (e.g. multiple network adapters), find
your IP yourself:

- **Windows:** `ipconfig` → look for "IPv4 Address" under your Wi-Fi/hotspot adapter.
- **macOS:** `ipconfig getifaddr en0` (or `en1`).
- **Linux:** `hostname -I`.

Then open `http://<that-ip>:8000` from the other device. Both devices must be on the
**same** network/hotspot.

---

## 5. Configuration

Everything tunable lives in `backend/config.yaml` — no code edits needed:

| Setting | What it does |
|---|---|
| `video_source.type` | `webcam` (default), `ip_camera`, or `thermal` (stub) |
| `video_source.webcam.device_index` | Which camera to use if you have more than one (try `0`, `1`, `2`...) |
| `video_source.resolution` | Requested capture width/height |
| `detection.primary_model` | Path to the main model — defaults to `yolov8n.pt` |
| `detection.custom_model` | Path to a fine-tuned custom-class model (see §6) |
| `detection.active_class_set` | `coco`, `custom`, or `both` |
| `detection.confidence_threshold` | Minimum confidence to draw a box (also adjustable live from the dashboard) |
| `detection.device` | `auto`, `cpu`, `cuda`, `cuda:0`, or `mps` |
| `server.port` | Change if `8000` is already in use |

---

## 6. Adding your own custom classes later

The default model only knows COCO's 80 everyday object classes (person, car, dog,
laptop, etc.). To detect something it wasn't trained on (a specific tool, a logo, a
lab part):

1. **Collect images.** ~50-100+ photos of the object, from different angles/lighting/
   backgrounds. More is better.
2. **Label them.** [Roboflow](https://roboflow.com) (free tier) is the fastest way —
   draw boxes, export in **YOLOv8 format**.
3. **Drop the export into:**
   ```
   backend/data/custom_dataset/images/train/
   backend/data/custom_dataset/images/val/
   backend/data/custom_dataset/labels/train/
   backend/data/custom_dataset/labels/val/
   ```
4. **List your class names** in `backend/classes_custom.yaml`.
5. **Train:**
   ```bash
   cd backend
   python train_custom.py --epochs 100
   ```
   This fine-tunes YOLOv8 on your classes and copies the result to
   `backend/models/custom_best.pt`. On a laptop CPU this can take a while — a free
   [Google Colab](https://colab.research.google.com) GPU notebook is a good option if
   you don't have a GPU (just copy the resulting `best.pt` back into
   `backend/models/`).
6. **Point config.yaml at it:**
   ```yaml
   detection:
     custom_model: "models/custom_best.pt"
     active_class_set: "both"   # or "custom" to only show your new classes
   ```
7. Restart `python main.py`. Your objects now show up alongside (or instead of)
   COCO's classes, and the dashboard's Custom/Both toggle switches between them live.

---

## 7. Going beyond COCO's 80 classes (optional, heavier)

If you eventually want the system to recognize **hundreds** of everyday object types
out of the box (not just the ones you've hand-labeled), `backend/prepare_dataset.py`
downloads and merges filtered subsets of **Open Images V7** (~600 classes) and
**Objects365** (365 classes) into one combined YOLO-format dataset you can train on.

This is a genuinely heavy step — tens of GB of images and hours of GPU training even
for a moderate class list — so it's **not required** to use the app. Read the
docstring at the top of `prepare_dataset.py` before running it; it explains the
`fiftyone` dependency, usage, and expected training time.

Once you have a trained `best.pt` from this process, treat it exactly like any other
model: point `detection.primary_model` at it in `config.yaml`. No code changes.

---

## 8. Camera source — webcam today, IP/5G camera later

The app is built around a `VideoSource` abstraction (`backend/video_source.py`) so
swapping the laptop webcam for a networked HD camera later is a **config change, not
a rewrite**:

```yaml
video_source:
  type: "ip_camera"
  ip_camera:
    url: "rtsp://<camera-ip>:554/stream1"
    protocol: "rtsp"
```

Notes for that future upgrade (see comments in `video_source.py` for more detail):

- The current setup streams MJPEG over Wi-Fi, which is fine for a demo but adds
  latency from frame-by-frame JPEG encoding.
- A future 5G/IP camera would benefit from switching to **WebRTC** (sub-200ms vs
  500ms-1s+ for MJPEG), running a smaller/quantized model (`yolov8n` or an exported
  ONNX/TensorRT build), and keeping the inference server close to the camera on the
  network path.
- None of that is required for this version — the interfaces are just designed so it
  slots in without restructuring everything else.

A `ThermalSource` stub is also scaffolded (not implemented) for a possible future
thermal/IR camera — see the docstring in `video_source.py`.

---

## 9. Project structure

```
realtime-object-detection/
├── backend/
│   ├── main.py                 # FastAPI app: video stream + stats/settings API
│   ├── detector.py             # Loads YOLOv8 model(s), runs inference, draws boxes
│   ├── video_source.py         # Webcam / IP camera / thermal-stub abstraction
│   ├── config.yaml             # All tunable settings
│   ├── classes_custom.yaml     # Your custom class names (bookkeeping)
│   ├── train_custom.py         # Fine-tune YOLOv8 on your own custom classes
│   ├── prepare_dataset.py      # Optional: build a broader Open Images+Objects365 dataset
│   ├── requirements.txt
│   ├── models/                 # Trained weights land here (yolov8n.pt auto-downloads)
│   └── data/custom_dataset/    # Your labeled images/ + labels/ go here
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
└── README.md
```

The frontend is plain HTML/CSS/JS (no build step) so there's nothing to install or
compile — FastAPI serves it directly at `http://localhost:8000`.

---

## 10. Troubleshooting

- **"Could not open webcam"** — another app (Zoom, Teams, browser tab) may already be
  using it. Close other apps, or try `device_index: 1` in `config.yaml` if you have
  more than one camera.
- **Low FPS on CPU** — expected with `yolov8n` on a laptop CPU (typically a few FPS
  to ~15-20 depending on hardware). This is normal without a GPU; it's still usable
  for a demo.
- **Can't reach the dashboard from another device** — confirm both devices are on the
  *same* Wi-Fi/hotspot network, and that your OS firewall isn't blocking incoming
  connections on port `8000`.
- **`pip install` fails on `torch`** — see [pytorch.org](https://pytorch.org/get-started/locally/)
  for a platform-specific install command if the default from `requirements.txt`
  doesn't match your OS/Python version.

---

## 11. Security note

This exposes the video feed on your local hotspot network with no authentication —
fine for a personal demo/dev setup, since only devices on your hotspot can reach it,
but don't expose port `8000` to the wider internet without adding auth in front of it.
#   R T O D S  
 