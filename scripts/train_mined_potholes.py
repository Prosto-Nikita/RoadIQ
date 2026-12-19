import json
from random import Random
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO
from compare_detectors import evaluate, target_boxes, iou
from train_czech_refinement import ROOT, DATASET

DATA = ROOT / 'data/rdd2022/yolo-czech-india-japan'
RUNS = ROOT / 'runs'
WEIGHTS = RUNS / 'roadiq-mixed-potholes/weights/best.pt'


def mine(model):
    rng = Random(42)
    frames = sorted((DATASET / 'images/train').glob('*.jpg'))
    candidates = []
    for path in rng.sample(frames, 380):
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        truth = [box for cls, box in target_boxes(path) if cls == 3]
        boxes = model.predict(frame, imgsz=512, conf=.10, classes=[3], device='cpu', verbose=False)[0].boxes
        for score, box in zip(boxes.conf.tolist(), boxes.xyxyn.numpy()):
            if all(iou(box, target) < .20 for target in truth):
                candidates.append((score, path, box, frame))
                break
    picks = sorted(candidates, key=lambda row: -row[0])[:36]
    sheet = Image.new('RGB', (1080, 960), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, (score, path, box, frame) in enumerate(picks):
        x, y = index % 6 * 180, index // 6 * 160
        tile = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((180, 138))
        sheet.paste(tile, (x, y))
        draw.rectangle((x+box[0]*180, y+box[1]*138, x+box[2]*180, y+box[3]*138), outline='red', width=2)
        draw.text((x+5, y+140), f'{index}  {score:.2f}', fill='black')
    sheet.save(RUNS / 'pothole-mining.jpg')
    (RUNS / 'pothole-mining.json').write_text(json.dumps([str(row[1]) for row in picks]), encoding='utf-8')


def train(model, indices):
    picks = json.loads((RUNS / 'pothole-mining.json').read_text(encoding='utf-8'))
    hard = [Path(picks[index]).name for index in indices]
    images = DATA / 'images/train'
    hard_paths = [images / name for name in hard]
    if not all(path.is_file() for path in hard_paths):
        raise ValueError('Missing hard negative in mixed training data')
    rng = Random(42)
    pool = sorted(path for path in images.glob('*.jpg') if path.name not in hard)
    replay = rng.sample(pool, 650)
    selected = replay + hard_paths * 5
    listing = DATA / 'train-mined-negatives.txt'
    listing.write_text(''.join(f'{path.as_posix()}\n' for path in selected), encoding='utf-8')
    config = DATA / 'mined-negatives.yaml'
    config.write_text(json.dumps({'path': DATA.as_posix(), 'train': listing.name,
                                 'val': str(DATASET / 'images/val'), 'names': ['D00', 'D10', 'D20', 'D40']},
                                 ensure_ascii=False), encoding='utf-8')
    model.train(data=str(config), epochs=1, imgsz=512, batch=8, workers=0, device='cpu',
                optimizer='AdamW', lr0=.00005, warmup_epochs=0, mosaic=0, plots=False,
                seed=42, project=str(RUNS), name='roadiq-mined-negatives')
    run = model.trainer.save_dir
    test = sorted((DATASET / 'images/test').glob('*.jpg'))
    assert len(test) == 420
    baseline = json.loads((RUNS / 'roadiq-mixed-potholes/comparison.json').read_text(encoding='utf-8'))['mixed']
    report = {'test_images': len(test), 'mined_frames': hard, 'previous': baseline,
              'candidate': evaluate(run / 'weights/best.pt', test, 512)}
    (run / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    import sys
    from pathlib import Path
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    detector = YOLO(WEIGHTS)
    if len(sys.argv) == 1:
        mine(detector)
    else:
        train(detector, [int(index) for index in sys.argv[1:]])
