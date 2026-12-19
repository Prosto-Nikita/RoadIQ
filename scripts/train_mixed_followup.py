import json
from pathlib import Path
from random import Random
import time

import cv2
import torch
from ultralytics import YOLO

from compare_detectors import evaluate
from train_czech_refinement import BASELINE, DATASET, ROOT


def wait_for_report(path, log):
    while True:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                pass
        if time.time() - log.stat().st_mtime > 600:
            print('Czech run stopped updating; proceeding with mixed data.', flush=True)
            return None
        time.sleep(30)


def mixed_training(data):
    rng = Random(42)
    source = data / 'yolo-czech-india-japan'
    selected = []
    images = sorted((source / 'images/train').glob('*.jpg'))
    for country in ('Czech', 'India', 'Japan'):
        potholes, others = [], []
        for image in images:
            if not image.name.startswith(country + '-'):
                continue
            label = source / 'labels/train' / (image.stem + '.txt')
            boxes = label.read_text(encoding='utf-8').splitlines()
            group = potholes if any(row.startswith('3 ') for row in boxes) else others
            group.append(image)
        if not potholes or not others:
            raise ValueError(f'Incomplete training data: {country}')
        count = min(len(others), max(350, 1200 - len(potholes)))
        selected.extend(potholes + rng.sample(others, count))
        print(f'{country}: {len(potholes)} pothole frames, {count} other frames', flush=True)
    images_file = source / 'training-pothole-focus.txt'
    images_file.write_text(''.join(f'{image.as_posix()}\n' for image in selected), encoding='utf-8')
    config = source / 'data-pothole-focus.yaml'
    config.write_text(json.dumps({'path': source.as_posix(), 'train': images_file.name,
                                 'val': 'images/val', 'names': ['D00', 'D10', 'D20', 'D40']},
                                 ensure_ascii=False), encoding='utf-8')
    return config


def main():
    runs = ROOT / 'runs'
    report = wait_for_report(runs / 'roadiq-yolo11-czech/comparison.json',
                             runs / 'yolo11-czech-training.log')
    if report:
        czech = report['czech_finetune']['0.12']
        baseline = report['previous']['0.12']
        potholes = czech['counts_by_class'][3][0]
        if (czech['precision'] >= 0.70 and czech['recall'] >= baseline['recall']
                and potholes > baseline['counts_by_class'][3][0]):
            print('Czech fine-tune reached the comparison targets.', flush=True)
            return
        print(f'Czech fine-tune: precision={czech["precision"]:.1%}, '
              f'recall={czech["recall"]:.1%}, potholes={potholes}. Starting mixed fine-tune.', flush=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    config = mixed_training(ROOT / 'data/rdd2022')
    model = YOLO(BASELINE)
    model.train(data=str(config), epochs=4, imgsz=512, batch=8, workers=0,
                device='cpu', optimizer='AdamW', lr0=0.0003, warmup_epochs=0.5,
                mosaic=0.0, plots=False, seed=42, project=str(runs), name='roadiq-mixed-potholes')
    run = Path(model.trainer.save_dir)
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    results = {'test_images': len(test), 'image_size': 512,
               'previous': report['previous'] if report else evaluate(BASELINE, test, 512),
               'mixed': evaluate(run / 'weights/best.pt', test, 512)}
    if report:
        results['czech_finetune'] = report['czech_finetune']
    (run / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
