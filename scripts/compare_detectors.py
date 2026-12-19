"""Choose video inference settings on validation, then report a held-out check."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from refine_detector import BASELINE, ROOT, samples


THRESHOLDS = (.12, .15, .20, .25, .30, .40)


def target_boxes(image):
    rows = (image.parents[2] / "labels" / image.parent.name / image.with_suffix(".txt").name).read_text().splitlines()
    targets = []
    for row in rows:
        cls, x, y, w, h = map(float, row.split())
        targets.append((int(cls), np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])))
    return targets


def iou(a, b):
    shared = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return shared / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - shared)


def evaluate(weights, paths, image_size):
    model = YOLO(weights)
    stats = {threshold: np.zeros((4, 3), dtype=int) for threshold in THRESHOLDS}
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unreadable image: {path.name}")
        result = model.predict(image, imgsz=image_size, conf=min(THRESHOLDS), device="cpu", verbose=False)[0]
        boxes = sorted(zip(result.boxes.conf.tolist(), result.boxes.cls.tolist(),
                           result.boxes.xyxyn.numpy()), key=lambda item: -item[0])
        truth = target_boxes(path)
        for threshold, counts in stats.items():
            available = list(truth)
            for confidence, raw_class, box in boxes:
                if confidence < threshold:
                    break
                label = int(raw_class)
                candidates = [(iou(box, gt), i) for i, (category, gt) in enumerate(available) if category == label]
                similarity, index = max(candidates, default=(0, -1))
                if similarity >= .5:
                    counts[label, 0] += 1
                    available.pop(index)
                else:
                    counts[label, 1] += 1
            for label, _ in available:
                counts[label, 2] += 1
    return {threshold: metrics(counts) for threshold, counts in stats.items()}


def metrics(counts):
    tp, fp, fn = counts.sum(axis=0)
    return {
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "macro_f1": float(np.mean(2 * counts[:, 0] / np.maximum(1, 2 * counts[:, 0] + counts[:, 1] + counts[:, 2]))),
        "counts_by_class": counts.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--candidate", type=Path, default=ROOT / "runs/roadiq-refinement/weights/best.pt")
    parser.add_argument("--reference-confidence", type=float, choices=THRESHOLDS, default=.25)
    parser.add_argument("--report", type=Path, default=ROOT / "runs/refinement-comparison.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    candidate = args.candidate
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    models = {"baseline": args.baseline, "refined": candidate}
    validation = samples("val", 40, 55)
    test = samples("test", 40, 55)
    profiles = {(name, size): weights for name, weights in models.items() for size in (512, 640)}
    val = {key: evaluate(weights, validation, key[1]) for key, weights in profiles.items()}
    key, confidence = max(
        ((key, threshold) for key in val for threshold in THRESHOLDS),
        key=lambda pair: (val[pair[0]][pair[1]]["macro_f1"], val[pair[0]][pair[1]]["precision"]),
    )
    name, size = key
    print(f"Selected on validation: {name}, {size}px, {confidence}", flush=True)
    old_test = evaluate(args.baseline, test, 512)
    selected_test = old_test if key == ("baseline", 512) else evaluate(models[name], test, size)
    summary = {
        "validation_images": len(validation), "test_images": len(test),
        "selection": {"model": name, "confidence": confidence, "image_size": size},
        "validation": {f"{model}-{resolution}": values for (model, resolution), values in val.items()},
        "baseline_confidence": args.reference_confidence,
        "baseline_test": old_test[args.reference_confidence],
        "selected_test": selected_test[confidence],
    }
    args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "validation"}, indent=2))


if __name__ == "__main__":
    main()
