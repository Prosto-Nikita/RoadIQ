"""Short, CPU-limited fine-tuning experiment on the existing RDD2022 splits."""
import argparse
from pathlib import Path
import random

import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rdd2022/yolo-czech-india"
EXPERIMENT = ROOT / "data/rdd2022/refinement"
BASELINE = ROOT / "runs/roadiq-20261214-095305/weights/best.pt"


def samples(split, per_class, background):
    rng = random.Random(42)
    labels = sorted((DATA / "labels" / split).glob("*.txt"))
    rng.shuffle(labels)
    groups = {str(i): [] for i in range(4)}
    groups["background"] = []
    for label in labels:
        classes = {line.split()[0] for line in label.read_text().splitlines() if line}
        for key in classes or {"background"}:
            groups[key].append(label.stem)
    names = set(groups["background"][:background])
    for key in map(str, range(4)):
        names.update(groups[key][:per_class])
    return [DATA / "images" / split / f"{stem}.jpg" for stem in sorted(names)]


def write_split(split, paths):
    listing = EXPERIMENT / f"{split}.txt"
    listing.write_text("".join(f"{path.as_posix()}\n" for path in paths), encoding="utf-8")
    return listing.as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Continue from the deployed weights using the complete split")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.full:
        YOLO(ROOT / "runs/roadiq-refinement/weights/best.pt").train(
            data=str(DATA / "data.yaml"), epochs=8, imgsz=512, batch=8, workers=0,
            device="cpu", freeze=10, optimizer="AdamW", lr0=0.0004,
            warmup_epochs=0, mosaic=.25, close_mosaic=2,
            project=str(ROOT / "runs"), name="roadiq-full-refinement", seed=42, plots=False,
        )
        return
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    train = samples("train", 120, 110)
    validation = samples("val", 55, 85)
    config = EXPERIMENT / "data.yaml"
    config.write_text(yaml.safe_dump({
        "path": DATA.as_posix(), "train": write_split("train", train),
        "val": write_split("val", validation),
        "names": ["D00", "D10", "D20", "D40"],
    }, allow_unicode=True), encoding="utf-8")
    print(f"Refinement: {len(train)} train, {len(validation)} validation", flush=True)
    YOLO(BASELINE).train(
        data=str(config), epochs=2, imgsz=512, batch=8, workers=0, device="cpu",
        freeze=10, optimizer="AdamW", lr0=0.0004, warmup_epochs=0, mosaic=0,
        project=str(ROOT / "runs"), name="roadiq-refinement", seed=42, plots=False,
    )


if __name__ == "__main__":
    main()
