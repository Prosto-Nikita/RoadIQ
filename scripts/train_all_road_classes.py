import json
from random import Random
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from compare_detectors import evaluate
from train_czech_refinement import ROOT, DATASET

DATA = ROOT / 'data/rdd2022/yolo-czech-india-japan'
RUNS = ROOT / 'runs'
WEIGHTS = RUNS / 'roadiq-mixed-potholes/weights/best.pt'
CLASSES = ('D00', 'D10', 'D20', 'D40')


def training_config():
    rng = Random(42)
    groups = {country: [[] for _ in range(5)] for country in ('Czech', 'India', 'Japan')}
    for path in sorted((DATA / 'images/train').glob('*.jpg')):
        boxes = (DATA / 'labels/train' / (path.stem + '.txt')).read_text().splitlines()
        labels = {int(row.split()[0]) for row in boxes if row.strip()} or {4}
        for label in sorted(labels):
            groups[path.name.split('-', 1)[0]][label].append(path)
    selected = set()
    for country, categories in groups.items():
        for label, paths in enumerate(categories):
            target = 55 if label < 4 else 45
            selected.update(rng.sample(paths, min(target, len(paths))))
        print(country, dict(zip((*CLASSES, 'background'), map(len, categories))), flush=True)
    mined = json.loads((RUNS / 'roadiq-mined-negatives/comparison.json').read_text(encoding='utf-8'))
    selected.update(DATA / 'images/train' / name for name in mined['mined_frames'])
    if not all(path.is_file() for path in selected):
        raise ValueError('Training list has missing images')
    excluded = {path.name for path in (DATASET / 'images/test').glob('*.jpg')}
    if any(path.name in excluded for path in selected):
        raise ValueError('Test frame in training list')
    listing = DATA / 'all-class-training.txt'
    listing.write_text(''.join(f'{path.as_posix()}\n' for path in sorted(selected)), encoding='utf-8')
    config = DATA / 'all-class-training.yaml'
    config.write_text(json.dumps({'path': DATA.as_posix(), 'train': listing.name,
                                 'val': str(DATASET / 'images/val'), 'names': CLASSES},
                                 ensure_ascii=False), encoding='utf-8')
    print(f'{len(selected)} distinct training frames', flush=True)
    return config, len(selected)


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    config, train_count = training_config()
    model = YOLO(WEIGHTS)
    model.train(data=str(config), epochs=1, imgsz=512, batch=8, workers=0, device='cpu',
                optimizer='AdamW', lr0=.000075, warmup_epochs=0, mosaic=0,
                plots=False, seed=42, project=str(RUNS), name='roadiq-all-classes')
    run = Path(model.trainer.save_dir)
    validation = sorted((DATASET / 'images/val').glob('*.jpg'))
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    assert len(test) == 420
    report = {'train_images': train_count, 'validation_images': len(validation), 'test_images': len(test)}
    prior = json.loads((RUNS / 'roadiq-mixed-potholes/comparison.json').read_text(encoding='utf-8'))['mixed']
    for name, weights in (('previous', WEIGHTS), ('candidate', run / 'weights/best.pt')):
        val = evaluate(weights, validation, 512)
        threshold = max(val, key=lambda x: (val[x]['macro_f1'], val[x]['precision']))
        result = prior if name == 'previous' else evaluate(weights, test, 512)
        report[name] = {'selected_threshold': threshold, 'validation': val, 'test': result}
    (run / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
