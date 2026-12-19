"""Expand RDD2022 training with Japan and compare on the frozen Czech/India test."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_rdd import prepare


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rdd2022"
COUNTRIES = ("Czech", "India", "Japan")
START = ROOT / "runs/roadiq-full-refinement/weights/best.pt"
FROZEN_TEST = DATA / "yolo-czech-india/data.yaml"
RUN = "roadiq-expanded"


def training_list(dataset):
    images = sorted((dataset / "images/train").glob("*.jpg"))
    labels = dataset / "labels/train"
    records = []
    counts = Counter()
    for image in images:
        rows = (labels / f"{image.stem}.txt").read_text(encoding="utf-8").splitlines()
        classes = {int(row.split()[0]) for row in rows if row}
        counts.update(classes)
        records.append((image, classes))
    if not images or set(counts) != set(range(4)):
        raise ValueError("The training split must include all four target classes.")
    # Give images of the least represented class two exposures per epoch.
    rare = min(counts, key=counts.get)
    paths = [image for image, _ in records]
    paths.extend(image for image, classes in records if rare in classes)
    return paths, {"unique_images": len(images), "exposures": len(paths), "images_by_class": counts, "oversampled_class": rare}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--resume", type=Path, help="Resume from the expanded run's last.pt")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    import torch
    import yaml
    from ultralytics import YOLO

    torch.set_num_threads(4)
    archives = [DATA / "raw" / f"RDD2022_{name}.zip" for name in COUNTRIES]
    for archive in [*archives, START, FROZEN_TEST]:
        if not archive.is_file():
            raise FileNotFoundError(archive)
    dataset = DATA / "yolo-czech-india-japan"
    if not (dataset / "data.yaml").is_file():
        print(prepare(archives, dataset), flush=True)
    paths, distribution = training_list(dataset)
    (dataset / "training-balanced.txt").write_text(
        "".join(f"{path.as_posix()}\n" for path in paths), encoding="utf-8",
    )
    config = dataset / "data-balanced.yaml"
    config.write_text(yaml.safe_dump({
        "path": dataset.as_posix(), "train": "training-balanced.txt",
        "val": "images/val", "test": "images/test", "names": ["D00", "D10", "D20", "D40"],
    }, allow_unicode=True), encoding="utf-8")
    print(json.dumps(distribution), flush=True)

    detector = YOLO(args.resume or START)
    if args.resume:
        detector.train(resume=True, device="cpu", workers=0)
    else:
        detector.train(
            data=str(config), epochs=args.epochs, imgsz=640, batch=8, workers=0,
            device="cpu", optimizer="AdamW", lr0=.0003, warmup_epochs=1,
            mosaic=.35, close_mosaic=3, patience=6, seed=42, plots=False,
            project=str(ROOT / "runs"), name=RUN,
        )
    run = Path(detector.trainer.save_dir)
    new = run / "weights/best.pt"
    reports = {}
    for label, weights, size in (("current", START, 512), ("expanded", new, 640)):
        result = YOLO(weights).val(
            data=str(FROZEN_TEST), split="test", imgsz=size, batch=8, workers=0,
            device="cpu", plots=False, project=str(run), name=f"frozen-test-{label}",
        )
        reports[label] = {
            "map50": result.box.map50, "map50_95": result.box.map,
            "precision": result.box.mp, "recall": result.box.mr,
            "map50_by_class": dict(zip([result.names[i] for i in result.box.ap_class_index], result.box.ap50.tolist())),
        }
    (run / "expanded-comparison.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
