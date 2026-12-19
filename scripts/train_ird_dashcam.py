from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import cv2
from PIL import Image
import torch
from ultralytics import YOLO

from compare_detectors import evaluate
from prepare_rdd import CLASSES
from train_czech_refinement import DATASET, ROOT

DATA = ROOT / 'data/rdd2022'
RAW = DATA / 'raw'
RUNS = ROOT / 'runs'
MIXED = DATA / 'yolo-czech-india-japan'
BASELINE = RUNS / 'roadiq-mixed-potholes/weights/best.pt'


def digest(path):
    with path.open('rb') as stream:
        return md5(stream.read()).hexdigest()


def annotation(data):
    rows = []
    for raw in data.decode('utf-8-sig').splitlines():
        if not raw.strip():
            continue
        label, x, y, w, h = raw.split()
        x, y, w, h = map(float, (x, y, w, h))
        if (int(label) not in range(5) or w <= 0 or h <= 0 or
                not (.0 <= x - w / 2 + 1e-5 and x + w / 2 <= 1.00001 and
                     .0 <= y - h / 2 + 1e-5 and y + h / 2 <= 1.00001)):
            raise ValueError(f'Invalid IRD annotation: {raw}')
        if label != '4':
            rows.append(raw)
    return rows


def prepare(test):
    label_zip = RAW / 'ird-IRD-Dataset_v1.0.0_labels_bbox.zip'
    if digest(label_zip) != 'f4cf1fa9c98405cd3a58fcbd0aab3a8e':
        raise ValueError('IRD label ZIP checksum mismatch')
    source = DATA / 'ird-dashcam'
    (source / 'images/train').mkdir(parents=True, exist_ok=True)
    (source / 'labels/train').mkdir(parents=True, exist_ok=True)
    old_hashes = {sha256(path.read_bytes()).digest() for path in test}
    rng = Random(53)
    selected = set()
    with ZipFile(label_zip) as labels, ZipFile(RAW / 'IRD-Dataset_v1.0.0_images_Dashcam.zip') as archive:
        images = {Path(key).stem: key for key in archive.namelist() if Path(key).suffix.lower() in ('.jpg', '.jpeg', '.png')}
        known = {Path(key).stem: key for key in labels.namelist() if Path(key).suffix == '.txt'}
        rows = {stem: annotation(labels.read(known[stem])) for stem in sorted(images.keys() & known.keys())}
        if len(rows) < 950:
            raise ValueError(f'Only {len(rows)} matching IRD dashcam labels')
        stats = Counter(int(row.split()[0]) for group in rows.values() for row in group)
        for cls in range(4):
            group = [stem for stem, boxes in rows.items() if any(int(row.split()[0]) == cls for row in boxes)]
            if not group:
                raise ValueError(f'Missing IRD class {cls}')
            selected.update(rng.sample(group, min(80, len(group))))
        backgrounds = [stem for stem, boxes in rows.items() if not boxes]
        selected.update(rng.sample(backgrounds, min(55, len(backgrounds))))
        extracted = []
        for stem in sorted(selected):
            member = images[stem]
            photo = archive.read(member)
            if sha256(photo).digest() in old_hashes:
                continue
            with Image.open(BytesIO(photo)) as image:
                image.verify()
            destination = source / 'images/train' / (stem + Path(member).suffix.lower())
            destination.write_bytes(photo)
            (source / 'labels/train' / (stem + '.txt')).write_text('\n'.join(rows[stem]) + ('\n' if rows[stem] else ''), encoding='utf-8')
            extracted.append(destination)
    print(f'IRD: {len(rows)} validated dashcam pairs, boxes {dict(stats)}, selected {len(extracted)}', flush=True)
    replay = rng.sample(sorted((MIXED / 'images/train').glob('*.jpg')), 460)
    listing = source / 'training-replay.txt'
    listing.write_text(''.join(f'{path.as_posix()}\n' for path in [*extracted, *replay]), encoding='utf-8')
    config = source / 'training-replay.yaml'
    config.write_text(json.dumps({'path': source.as_posix(), 'train': listing.name,
                                 'val': str(DATASET / 'images/val'), 'names': CLASSES},
                                 ensure_ascii=False), encoding='utf-8')
    return config, len(rows), len(extracted), len(replay), stats


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    if len(test) != 420:
        raise ValueError('Expected 420 Czech test frames')
    config, available, count, replay, stats = prepare(test)
    model = YOLO(BASELINE)
    model.train(data=str(config), epochs=1, imgsz=512, batch=8, workers=0, device='cpu',
                optimizer='AdamW', lr0=.000075, warmup_epochs=0, mosaic=0,
                plots=False, seed=53, project=str(RUNS), name='roadiq-ird-dashcam')
    run = Path(model.trainer.save_dir)
    previous = json.loads((RUNS / 'roadiq-mixed-potholes/comparison.json').read_text(encoding='utf-8'))['mixed']
    report = {'test_images': len(test), 'ird_pairs': available, 'ird_train_images': count,
              'replay_images': replay, 'ird_boxes_by_class': dict(stats), 'previous': previous,
              'candidate': evaluate(run / 'weights/best.pt', test, 512)}
    (run / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
