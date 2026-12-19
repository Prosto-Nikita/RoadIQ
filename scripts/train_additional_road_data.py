import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import cv2
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from compare_detectors import evaluate, target_boxes
from prepare_rdd import CLASSES, SPLITS, prepare_archive
from train_czech_refinement import DATASET, ROOT

DATA = ROOT / 'data/rdd2022'
RUNS = ROOT / 'runs'
US = DATA / 'yolo-us-review'
MIXED = DATA / 'yolo-czech-india-japan'
BASELINE = RUNS / 'roadiq-mixed-potholes/weights/best.pt'


def audit(paths):
    report = Counter()
    for path in paths:
        report['images'] += 1
        boxes = target_boxes(path)
        report['without_target_boxes'] += not boxes
        for label, box in boxes:
            if label not in range(4) or min(box) < -1e-6 or max(box) > 1.000001 or any(box[2:] <= box[:2]):
                raise ValueError(f'Invalid annotation: {path.name}, {label}, {box}')
            report[CLASSES[label]] += 1
            report['very_small_boxes'] += int((box[2] - box[0]) * (box[3] - box[1]) < .001)
    return report


def visual_review(paths, filename):
    groups = [[] for _ in CLASSES]
    for path in paths:
        for category in {label for label, _ in target_boxes(path)}:
            groups[category].append(path)
    rng = Random(31)
    sheet = Image.new('RGB', (1320, 860), 'white')
    draw = ImageDraw.Draw(sheet)
    for category, group in enumerate(groups):
        for col, path in enumerate(rng.sample(group, min(6, len(group)))):
            index = 6 * category + col
            x, y = 220 * col, 215 * category
            with Image.open(path) as image:
                sheet.paste(image.convert('RGB').resize((220, 195)), (x, y))
            for label, box in target_boxes(path):
                draw.rectangle((x+220*box[0], y+195*box[1], x+220*box[2], y+195*box[3]),
                               outline=('red', 'cyan', 'yellow', 'lime')[label], width=2)
            draw.text((x+2, y+197), f'{index} {CLASSES[category]} {path.stem[-16:]}', fill='black')
    sheet.save(RUNS / filename)


def prepare():
    old_test = sorted((DATASET / 'images/test').glob('*.jpg'))
    old_train = sorted((MIXED / 'images/train').glob('*.jpg'))
    if len(old_test) != 420:
        raise ValueError('Expected the same 420 Czech frames')
    visual_review(old_test, 'annotation-review-czech.jpg')
    report = {'old_test': audit(old_test), 'old_train': audit(old_train)}
    manifest = US / 'source-audit.json'
    if not manifest.is_file():
        for kind in ('images', 'labels'):
            for split in SPLITS:
                (US / kind / split).mkdir(parents=True, exist_ok=True)
        stats = {split: {'images': 0, 'without_target_boxes': 0, 'boxes': Counter()} for split in SPLITS}
        hashes = {sha256(path.read_bytes()).digest() for path in old_test}
        archive = DATA / 'raw/RDD2022_United_States.zip'
        source = prepare_archive(archive, US, stats, hashes)
        manifest.write_text(json.dumps({'archive': source, 'splits': stats}, indent=2), encoding='utf-8')
    new_train = sorted((US / 'images/train').glob('*.jpg'))
    report['us_train'] = audit(new_train)
    report['us_source'] = json.loads(manifest.read_text(encoding='utf-8'))
    visual_review(new_train, 'annotation-review-us.jpg')
    (RUNS / 'annotation-review.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def train(excluded_names):
    rng = Random(43)
    paths = sorted((US / 'images/train').glob('*.jpg'))
    paths = [path for path in paths if path.name not in excluded_names]
    groups = [[path for path in paths if any(label == cls for label, _ in target_boxes(path))]
              for cls in range(4)]
    selected = set()
    for group in groups:
        selected.update(rng.sample(group, min(80, len(group))))
    backgrounds = [path for path in paths if not target_boxes(path)]
    selected.update(rng.sample(backgrounds, min(45, len(backgrounds))))
    new_count = len(selected)
    if not new_count:
        raise ValueError('No new training frames')
    selected.update(rng.sample(sorted((MIXED / 'images/train').glob('*.jpg')), 460))
    listing = DATA / 'training-us-replay.txt'
    listing.write_text(''.join(f'{path.as_posix()}\n' for path in sorted(selected)), encoding='utf-8')
    config = DATA / 'training-us-replay.yaml'
    config.write_text(json.dumps({'path': DATA.as_posix(), 'train': listing.name,
                                 'val': str(DATASET / 'images/val'), 'names': CLASSES},
                                 ensure_ascii=False), encoding='utf-8')
    model = YOLO(BASELINE)
    print(f'{new_count} new frames and {len(selected)-new_count} replay frames', flush=True)
    model.train(data=str(config), epochs=1, imgsz=512, batch=8, workers=0, device='cpu',
                optimizer='AdamW', lr0=.000075, warmup_epochs=0, mosaic=0,
                plots=False, seed=43, project=str(RUNS), name='roadiq-us-replay')
    run = Path(model.trainer.save_dir)
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    assert len(test) == 420
    previous = json.loads((RUNS / 'roadiq-mixed-potholes/comparison.json').read_text(encoding='utf-8'))['mixed']
    result = {'test_images': len(test), 'new_train_images': new_count, 'train_images': len(selected),
              'previous': previous, 'candidate': evaluate(run / 'weights/best.pt', test, 512)}
    (run / 'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    import sys
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        train(set(sys.argv[2:]))

