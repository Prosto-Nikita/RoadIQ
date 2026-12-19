import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from compare_detectors import evaluate
from train_czech_refinement import DATASET, ROOT


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    validation = sorted((DATASET / 'images/val').glob('*.jpg'))
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    assert len(test) == 420
    output = ROOT / 'runs/external-road-models.json'
    report = {'test_images': len(test), 'validation_images': len(validation)}
    directory = ROOT / 'data/rdd2022/weights'
    for name in ('yolo11s', 'yolov8s'):
        weights = directory / f'external-{name}_seed42_best.pt'
        model = YOLO(weights)
        if [str(model.names[i]).strip().upper() for i in range(len(model.names))] != ['D00', 'D10', 'D20', 'D40']:
            raise ValueError(f'Unexpected class list: {model.names}')
        val = evaluate(weights, validation, 512)
        threshold = max(val, key=lambda x: (val[x]['macro_f1'], val[x]['precision']))
        scores = evaluate(weights, test, 512)
        report[name] = {'selected_threshold': threshold, 'validation': val, 'test': scores}
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(name, threshold, scores[threshold], flush=True)


if __name__ == '__main__':
    main()
