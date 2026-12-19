import json
from functools import partial

import cv2
import torch

import compare_detectors as comparison
from train_czech_refinement import DATASET, ROOT


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    weights = ROOT / 'runs/roadiq-mixed-potholes/weights/best.pt'
    comparison.THRESHOLDS = (.01, .02, .03, .04, .05, .06, .08, .10, .12, .15, .20)
    evaluate = partial(comparison.evaluate, weights, image_size=512)
    validation = evaluate(sorted((DATASET / 'images/val').glob('*.jpg')))

    def pothole_f1(entry):
        _, metrics = entry
        tp, fp, fn = metrics['counts_by_class'][3]
        return 2 * tp / max(1, 2 * tp + fp + fn)

    chosen = max(validation.items(), key=pothole_f1)[0]
    print(f'Validation selected {chosen}', flush=True)
    test = evaluate(sorted((DATASET / 'images/test').glob('*.jpg')))
    report = {'threshold': chosen, 'validation': validation, 'test': test}
    output = ROOT / 'runs/pothole-threshold-calibration.json'
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({threshold: test[threshold]['counts_by_class'][3] for threshold in (.12, chosen)}))


if __name__ == '__main__':
    main()
