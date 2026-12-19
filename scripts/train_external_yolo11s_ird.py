from collections import Counter
from hashlib import sha256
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
from train_ird_dashcam import CLASSES, DATA, RAW, RUNS, annotation, digest

TEST = ((160, 239), (490, 569), (820, 899))
VALIDATION = ((340, 409),)
GUARD = 15
WEIGHTS = DATA / 'weights/external-yolo11s_seed42_best.pt'


def in_blocks(number, blocks, margin=0):
    return any(start - margin <= number <= end + margin for start, end in blocks)


def prepare():
    source = DATA / 'ird-dashcam-yolo11s'
    labels_zip = RAW / 'ird-IRD-Dataset_v1.0.0_labels_bbox.zip'
    if digest(labels_zip) != 'f4cf1fa9c98405cd3a58fcbd0aab3a8e':
        raise ValueError('IRD label ZIP checksum mismatch')
    with ZipFile(labels_zip) as labels, ZipFile(RAW / 'IRD-Dataset_v1.0.0_images_Dashcam.zip') as archive:
        names = {Path(key).stem: key for key in archive.namelist() if Path(key).suffix.lower() in ('.jpg', '.jpeg', '.png')}
        known = {Path(key).stem: key for key in labels.namelist() if Path(key).suffix == '.txt'}
        rows = {stem: annotation(labels.read(known[stem])) for stem in sorted(names.keys() & known.keys())}
        numbers = {stem: int(stem.rsplit('_', 1)[-1]) for stem in rows}
        test = [stem for stem, number in numbers.items() if in_blocks(number, TEST)]
        val = [stem for stem, number in numbers.items() if in_blocks(number, VALIDATION)]
        train = [stem for stem, number in numbers.items() if not in_blocks(number, TEST + VALIDATION, GUARD)]
        if len(test) != 240 or len(val) != 70:
            raise ValueError(f'Unexpected frame counts: test={len(test)}, validation={len(val)}')
        rng = Random(53)
        selected = set()
        for cls in range(4):
            group = [stem for stem in train if any(int(row.split()[0]) == cls for row in rows[stem])]
            selected.update(rng.sample(group, min(95, len(group))))
        backgrounds = [stem for stem in train if not rows[stem]]
        selected.update(rng.sample(backgrounds, min(65, len(backgrounds))))
        seen = set()
        split_paths = {}
        split_stats = {}
        for split, stems in (('test', test), ('val', val), ('train', sorted(selected))):
            (source / 'images' / split).mkdir(parents=True, exist_ok=True)
            (source / 'labels' / split).mkdir(parents=True, exist_ok=True)
            paths = []
            counts = Counter()
            for stem in stems:
                key = names[stem]
                data = archive.read(key)
                content_id = sha256(data).digest()
                if content_id in seen and split != 'test':
                    continue
                seen.add(content_id)
                with Image.open(BytesIO(data)) as decoded:
                    decoded.verify()
                path = source / 'images' / split / (stem + Path(key).suffix.lower())
                path.write_bytes(data)
                label = source / 'labels' / split / (stem + '.txt')
                label.write_text(''.join(f'{row}\n' for row in rows[stem]), encoding='utf-8')
                paths.append(path)
                counts.update(int(row.split()[0]) for row in rows[stem])
            split_paths[split] = paths
            split_stats[split] = {'images': len(paths), 'boxes': {cls: counts[i] for i, cls in enumerate(CLASSES)}}
            listing = source / (split + '.txt')
            listing.write_text(''.join(f'{path.as_posix()}\n' for path in paths), encoding='utf-8')
    config = source / 'data.yaml'
    config.write_text(json.dumps({'path': source.as_posix(), 'train': 'train.txt',
                                 'val': 'val.txt', 'test': 'test.txt', 'names': CLASSES},
                                 ensure_ascii=False), encoding='utf-8')
    return config, split_paths, split_stats


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    config, splits, stats = prepare()
    model = YOLO(WEIGHTS)
    if list(model.names.values()) != list(CLASSES):
        raise ValueError(f'Unexpected model class mapping: {model.names}')
    print(json.dumps(stats), flush=True)
    report = {'splits': stats, 'test_blocks': TEST, 'validation_blocks': VALIDATION,
              'guard_frames': GUARD, 'resolution': 512,
              'before': evaluate(WEIGHTS, splits['test'], 512)}
    (RUNS / 'ird-yolo11s-before.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Before at 0.12: {report["before"][.12]["counts_by_class"]}', flush=True)
    model.train(data=str(config), epochs=1, imgsz=512, batch=8, workers=0, device='cpu',
                optimizer='AdamW', lr0=.000075, warmup_epochs=0, mosaic=0,
                plots=False, seed=53, project=str(RUNS), name='roadiq-ird-yolo11s')
    run = Path(model.trainer.save_dir)
    report['after'] = evaluate(run / 'weights/best.pt', splits['test'], 512)
    (run / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'After at 0.12: {report["after"][.12]["counts_by_class"]}', flush=True)


if __name__ == '__main__':
    main()
