from collections import Counter
import json
from random import Random
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from compare_detectors import evaluate, iou, target_boxes
from train_czech_refinement import DATASET, ROOT


def audit(model, paths):
    found = Counter()
    for path in paths:
        targets = [box for cls, box in target_boxes(path) if cls == 3]
        if not targets:
            continue
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        boxes = model.predict(image, imgsz=512, conf=0.01, device='cpu', verbose=False)[0].boxes
        predictions = list(zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.numpy()))
        for target in targets:
            overlaps = [(cls, conf, iou(box, target)) for cls, conf, box in predictions]
            if any(cls == 3 and conf >= .12 and overlap >= .5 for cls, conf, overlap in overlaps):
                found['correct'] += 1
            elif any(cls == 3 and overlap >= .5 for cls, _, overlap in overlaps):
                found['low_confidence'] += 1
            elif any(cls != 3 and overlap >= .5 for cls, _, overlap in overlaps):
                found['other_class'] += 1
            elif any(cls == 3 and overlap >= .2 for cls, _, overlap in overlaps):
                found['poor_localization'] += 1
            else:
                found['no_nearby_pothole_box'] += 1
    return dict(found)


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    previous = ROOT / 'runs/roadiq-mixed-potholes/weights/best.pt'
    model = YOLO(previous)
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    if len(test) != 420:
        raise ValueError(f'Expected 420 test frames, found {len(test)}')
    validation = sorted((DATASET / 'images/val').glob('*.jpg'))
    print('Previous model, Czech validation:', audit(model, validation), flush=True)
    source = ROOT / 'data/rdd2022/yolo-czech-india-japan'
    rng = Random(42)
    selected = []
    images = sorted((source / 'images/train').glob('*.jpg'))
    for country in ('Czech', 'India', 'Japan'):
        positive, negative = [], []
        for path in images:
            if path.name.startswith(country + '-'):
                rows = (source / 'labels/train' / (path.stem + '.txt')).read_text().splitlines()
                group = positive if any(row.startswith('3 ') for row in rows) else negative
                group.append(path)
        selected.extend(rng.sample(positive, min(105, len(positive))))
        selected.extend(rng.sample(negative, min(145, len(negative))))
    train = source / 'train-pothole-calibration.txt'
    train.write_text(''.join(f'{path.as_posix()}\n' for path in selected), encoding='utf-8')
    config = source / 'pothole-calibration.yaml'
    config.write_text(json.dumps({'path': source.as_posix(), 'train': train.name,
                                 'val': str(DATASET / 'images/val'),
                                 'names': ['D00', 'D10', 'D20', 'D40']}, ensure_ascii=False), encoding='utf-8')
    print(f'Training frames: {len(selected)}', flush=True)
    model.train(data=str(config), epochs=2, imgsz=512, batch=8, workers=0, device='cpu',
                freeze=10, optimizer='AdamW', lr0=.0002, warmup_epochs=0, mosaic=0,
                plots=False, seed=42, project=str(ROOT / 'runs'), name='roadiq-pothole-diagnosis')
    run = model.trainer.save_dir
    weights = run / 'weights/best.pt'
    report = {'test_images': len(test), 'previous': evaluate(previous, test, 512),
              'candidate': evaluate(weights, test, 512),
              'previous_error_audit': audit(YOLO(previous), test),
              'candidate_error_audit': audit(YOLO(weights), test)}
    (run / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(run / 'comparison.json', flush=True)


if __name__ == '__main__':
    main()
