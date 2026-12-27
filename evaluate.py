"""Evaluate the trained gun detector on the held-out validation set.

The validation set has 67 gun images (none of them, or their augmented copies,
are in the training set) and 67 photos with no gun, so false alarms are measured too.

Reports:
  - box-level metrics from Ultralytics: precision, recall, mAP50, mAP50-95
  - image-level results at the demo's alert threshold: does an image get flagged?

Usage:
    python evaluate.py                                   # defaults below
    python evaluate.py --weights path/to/best.pt --conf 0.45
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def image_level(model, image_dir: Path, label_dir: Path, conf: float, imgsz: int) -> dict:
    """An image counts as 'gun' if its label file has a box; flagged if any detection >= conf."""
    tp = fp = fn = tn = 0
    misses, false_alarms = [], []
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for img in images:
        label = label_dir / (img.stem + ".txt")
        has_gun = label.exists() and label.read_text().strip() != ""
        result = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
        flagged = len(result.boxes) > 0
        if has_gun and flagged:
            tp += 1
        elif has_gun:
            fn += 1
            misses.append(img.name)
        elif flagged:
            fp += 1
            false_alarms.append(img.name)
        else:
            tn += 1
    total = tp + fp + fn + tn
    return {
        "threshold": conf,
        "images": total,
        "gun_images": tp + fn,
        "no_gun_images": fp + tn,
        "caught": tp,
        "missed": fn,
        "false_alarms": fp,
        "correctly_clear": tn,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "false_alarm_rate": round(fp / (fp + tn), 3) if fp + tn else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "accuracy": round((tp + tn) / total, 3) if total else None,
        "missed_images": misses,
        "false_alarm_images": false_alarms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs/detect/gun_detector-31/weights/best.pt"))
    parser.add_argument("--data", default=str(ROOT / "datasets"))
    parser.add_argument("--conf", type=float, default=0.45, help="the demo's default alert threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default=str(ROOT / "results/metrics.json"))
    args = parser.parse_args()

    data_dir = Path(args.data)
    yaml_path = Path(args.out).parent / "eval_data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        f"path: {data_dir.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n- gun\n"
    )

    model = YOLO(args.weights)
    val = model.val(data=str(yaml_path), imgsz=args.imgsz, split="val", plots=False, verbose=False)
    box = {
        "precision": round(float(val.box.mp), 3),
        "recall": round(float(val.box.mr), 3),
        "mAP50": round(float(val.box.map50), 3),
        "mAP50-95": round(float(val.box.map), 3),
    }
    images = image_level(model, data_dir / "images/val", data_dir / "labels/val", args.conf, args.imgsz)

    weights = Path(args.weights).resolve()
    shown = weights.relative_to(ROOT).as_posix() if weights.is_relative_to(ROOT) else weights.name
    report = {"weights": shown, "box_level": box, "image_level": images}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({"box_level": box, "image_level": {k: v for k, v in images.items() if not k.endswith("_images") or isinstance(v, int)}}, indent=2))


if __name__ == "__main__":
    main()
