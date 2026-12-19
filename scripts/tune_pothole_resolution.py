import json

import cv2
import torch

import compare_detectors as comparison
from train_czech_refinement import DATASET, ROOT


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    weights = ROOT / 'runs/roadiq-mixed-potholes/weights/best.pt'
    comparison.THRESHOLDS = (.01, .02, .03, .04, .05, .06, .08, .10, .12, .15, .20)
    validation = sorted((DATASET / 'images/val').glob('*.jpg'))
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    assert len(test) == 420
    choices = []
    profiles = {}
    for size in (512, 768, 960):
        metrics = comparison.evaluate(weights, validation, size)
        profiles[size] = metrics
        for threshold, result in metrics.items():
            tp, fp, fn = result['counts_by_class'][3]
            choices.append((2 * tp / max(1, 2 * tp + fp + fn), tp, -fp, size, threshold))
        print(f'Validated {size}', flush=True)
    _, _, _, size, threshold = max(choices)
    test_result = comparison.evaluate(weights, test, size)
    report = {'resolution': size, 'threshold': threshold, 'test_images': len(test),
              'validation_profiles': profiles, 'test': test_result}
    path = ROOT / 'runs/pothole-resolution-comparison.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(size, threshold, test_result[threshold], flush=True)


if __name__ == '__main__':
    main()
