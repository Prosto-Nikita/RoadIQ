import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from compare_detectors import evaluate


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/rdd2022/yolo-czech'
BASELINE = ROOT / 'runs/roadiq-full-refinement/weights/best.pt'


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    test_images = sorted((DATASET / 'images/test').glob('*.jpg'))
    if len(test_images) != 420:
        raise ValueError(f'Expected the 420-image Czech holdout, got {len(test_images)}.')
    model = YOLO(BASELINE)
    model.train(data=str(DATASET / 'data.yaml'), epochs=4, imgsz=512, batch=8,
                device='cpu', workers=0, optimizer='AdamW', lr0=0.0003,
                warmup_epochs=0.5, mosaic=0.0, fliplr=0.0, plots=False, seed=42,
                project=str(ROOT / 'runs'), name='roadiq-yolo11-czech')
    run = Path(model.trainer.save_dir)
    report = {'test_images': len(test_images), 'image_size': 512}
    for key, weights in (('previous', BASELINE), ('czech_finetune', run / 'weights/best.pt')):
        report[key] = evaluate(weights, test_images, 512)
    (run / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(run / 'comparison.json', flush=True)


if __name__ == '__main__':
    main()
