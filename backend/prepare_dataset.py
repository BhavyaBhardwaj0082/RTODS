"""
prepare_dataset.py  (OPTIONAL - v2 / background task, not needed to run the app today)

--------------------------------------------------------------------------
WHAT THIS IS FOR
--------------------------------------------------------------------------
The app ships pointing at plain COCO-pretrained yolov8n.pt (80 classes) so
it works today with zero setup. This script is the on-ramp to a much
broader model - it downloads filtered subsets of two large public
datasets, converts + merges them into one YOLO-format dataset, so you can
train a model that recognizes hundreds of classes instead of 80:

  - Open Images V7  (~600 classes: vehicles, animals, tools, food,
    furniture, appliances, clothing, electronics, etc.)
  - Objects365      (365 classes, different source images/labeling -
    adds coverage and reinforces classes with more examples)

After dedupe (e.g. "Car" appearing in both), you land around ~600-750
distinct classes - the practical ceiling for "as close to everything as
you can get" with existing public data.

--------------------------------------------------------------------------
BEFORE YOU RUN THIS
--------------------------------------------------------------------------
- This downloads real (if filtered) data and is heavy: tens of GB of
  images even for a modest class list, and training afterwards realistically
  takes hours on a good consumer GPU, or is impractical on CPU alone. If
  your laptop doesn't have a GPU, run the training step on Google Colab or
  a rented GPU instance instead - you only need to do this once, then
  reuse the resulting best.pt like any other model file.
- Install the extra dependency first (not in the base requirements.txt,
  since it's only needed for this one-time step):
      pip install fiftyone

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
    python prepare_dataset.py --classes car,person,dog,laptop,wrench \\
        --max-per-class 500

    python prepare_dataset.py --classes-file my_broad_class_list.txt

This writes:
    data/broad_dataset/images/{train,val}/
    data/broad_dataset/labels/{train,val}/
    data/broad_dataset/data.yaml

Then train with, e.g.:
    yolo detect train data=data/broad_dataset/data.yaml model=yolov8s.pt epochs=100 imgsz=640

...and once you have a best.pt, point config.yaml's detection.primary_model
at it. No other code changes needed - the backend loads whatever model
path is in config.yaml.
--------------------------------------------------------------------------
"""

import argparse
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data" / "broad_dataset"


def parse_class_list(args) -> list:
    if args.classes:
        return [c.strip() for c in args.classes.split(",") if c.strip()]
    if args.classes_file:
        with open(args.classes_file) as f:
            return [line.strip() for line in f if line.strip()]
    raise SystemExit("Provide --classes \"a,b,c\" or --classes-file path.txt")


def download_open_images(classes: list, max_per_class: int, out_dir: Path):
    """Download only the requested classes from Open Images V7 via FiftyOne,
    and export in YOLO format. FiftyOne supports partial/class-filtered
    downloads so you don't pull the full multi-terabyte dataset."""
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        raise SystemExit("Missing dependency. Run: pip install fiftyone")

    print(f"Downloading Open Images V7 subset for classes: {classes}")
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=classes,
        max_samples=max_per_class * len(classes),
        dataset_name="open_images_subset",
    )

    export_dir = out_dir / "_raw_open_images"
    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="detections",
        classes=classes,
    )
    return export_dir


def download_objects365(classes: list, max_per_class: int, out_dir: Path):
    """Download the requested classes from Objects365 via FiftyOne, same
    pattern as Open Images above - filtered subset, not the full dataset."""
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        raise SystemExit("Missing dependency. Run: pip install fiftyone")

    print(f"Downloading Objects365 subset for classes: {classes}")
    dataset = foz.load_zoo_dataset(
        "objects365",
        split="train",
        label_types=["detections"],
        classes=classes,
        max_samples=max_per_class * len(classes),
        dataset_name="objects365_subset",
    )

    export_dir = out_dir / "_raw_objects365"
    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="detections",
        classes=classes,
    )
    return export_dir


def merge_and_dedupe(open_images_dir: Path, objects365_dir: Path, out_dir: Path, classes: list):
    """Merges the two YOLO-format exports into a single dataset directory
    with one combined, deduped class list + data.yaml. Class name matching
    is case-insensitive/whitespace-normalized (e.g. "Car" == "car")."""
    normalized = {}
    for c in classes:
        key = c.strip().lower()
        normalized.setdefault(key, c.strip())
    final_class_list = list(normalized.values())

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for src_dir, tag in ((open_images_dir, "oi"), (objects365_dir, "o365")):
        if not src_dir.exists():
            continue
        for split in ("train", "val"):
            img_src = src_dir / "images" / split
            lbl_src = src_dir / "labels" / split
            if not img_src.exists():
                continue
            for img_path in img_src.glob("*"):
                dest_name = f"{tag}_{img_path.name}"
                shutil.copy(img_path, out_dir / "images" / split / dest_name)
                lbl_path = lbl_src / (img_path.stem + ".txt")
                if lbl_path.exists():
                    shutil.copy(lbl_path, out_dir / "labels" / split / (Path(dest_name).stem + ".txt"))

    data_yaml = out_dir / "data.yaml"
    with open(data_yaml, "w") as f:
        f.write(f"path: {out_dir}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, name in enumerate(final_class_list):
            f.write(f"  {i}: {name}\n")

    print(f"\nMerged dataset written to {out_dir}")
    print(f"Combined class count: {len(final_class_list)}")
    print(f"data.yaml: {data_yaml}")


def main():
    parser = argparse.ArgumentParser(description="Prepare a merged Open Images V7 + Objects365 dataset")
    parser.add_argument("--classes", help="Comma-separated class list")
    parser.add_argument("--classes-file", help="Path to a text file, one class name per line")
    parser.add_argument("--max-per-class", type=int, default=300, help="Max images per class, per dataset")
    args = parser.parse_args()

    classes = parse_class_list(args)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    oi_dir = download_open_images(classes, args.max_per_class, OUT_DIR)
    o365_dir = download_objects365(classes, args.max_per_class, OUT_DIR)
    merge_and_dedupe(oi_dir, o365_dir, OUT_DIR, classes)

    print("\nNext step - train, e.g.:")
    print(f"  yolo detect train data={OUT_DIR / 'data.yaml'} model=yolov8s.pt epochs=100 imgsz=640")


if __name__ == "__main__":
    main()
