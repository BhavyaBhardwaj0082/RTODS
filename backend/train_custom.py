"""
train_custom.py

Fine-tunes a YOLOv8 model on your own custom classes (things the primary
model doesn't already detect - a specific tool, a logo, a lab-specific
object, etc.).

--------------------------------------------------------------------------
BEFORE RUNNING THIS:
--------------------------------------------------------------------------
1. Collect ~50-100+ images per new class (more is better). Photos from
   different angles/lighting/backgrounds generalize much better than a
   single clean shot repeated.
2. Label them in YOLO format (one .txt per image: "class_id cx cy w h",
   normalized 0-1). Roboflow's free tier (https://roboflow.com) is the
   fastest way to do this by hand and export directly in YOLO format.
3. Put the result here:
       backend/data/custom_dataset/images/train/*.jpg
       backend/data/custom_dataset/images/val/*.jpg
       backend/data/custom_dataset/labels/train/*.txt
       backend/data/custom_dataset/labels/val/*.txt
4. Update classes_custom.yaml with your class names (for your own
   bookkeeping) and the `names` list below / in the generated data.yaml.
5. Run:  python train_custom.py

Once training finishes, the best weights land at:
    models/custom_best.pt

Then point config.yaml's detection.custom_model at that path and set
detection.active_class_set to "custom" or "both".
--------------------------------------------------------------------------
"""

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data" / "custom_dataset"
MODELS_DIR = BASE_DIR / "models"


def load_custom_class_names() -> list:
    classes_path = BASE_DIR / "classes_custom.yaml"
    with open(classes_path, "r") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("classes") or []
    if not names:
        raise SystemExit(
            "No classes found in classes_custom.yaml. Uncomment/add your class "
            "names there before training."
        )
    return names


def write_data_yaml(class_names: list) -> Path:
    data_yaml = {
        "path": str(DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    out_path = DATASET_DIR / "data.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    return out_path


def check_dataset_populated():
    train_imgs = list((DATASET_DIR / "images" / "train").glob("*")) if (DATASET_DIR / "images" / "train").exists() else []
    if not train_imgs:
        raise SystemExit(
            f"No training images found under {DATASET_DIR / 'images' / 'train'}.\n"
            "Add labeled images/labels there first (see the docstring at the top "
            "of this file for the expected layout)."
        )


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on custom classes")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Starting checkpoint (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="'cpu', 'cuda', 'cuda:0', or 'auto'")
    args = parser.parse_args()

    class_names = load_custom_class_names()
    check_dataset_populated()
    data_yaml_path = write_data_yaml(class_names)

    print(f"Training on {len(class_names)} custom class(es): {class_names}")
    print(f"Using dataset spec: {data_yaml_path}")

    device = None if args.device == "auto" else args.device

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(BASE_DIR / "runs"),
        name="custom_train",
    )

    # Copy the best checkpoint into models/ so config.yaml can point at a
    # stable path instead of a runs/.../weights/best.pt that changes per run.
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    dest = MODELS_DIR / "custom_best.pt"
    if best_weights.exists():
        shutil.copy(best_weights, dest)
        print(f"\nDone. Best weights copied to: {dest}")
        print("Now set detection.custom_model: \"models/custom_best.pt\" in config.yaml")
        print('and detection.active_class_set to "custom" or "both".')
    else:
        print(f"\nTraining finished but best.pt wasn't found at {best_weights} - check runs/custom_train/weights/")


if __name__ == "__main__":
    main()
