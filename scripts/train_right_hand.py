import json
from pathlib import Path

from compare_detectors import evaluate
from prepare_rdd import prepare
import torch
from ultralytics import YOLO


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / 'data/rdd2022'
    dataset = data / 'yolo-czech'
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if not (dataset / 'data.yaml').is_file():
        print(prepare([data / 'raw/RDD2022_Czech.zip'], dataset), flush=True)
    model = YOLO(data / 'weights/yolo26n.pt')
    model.train(data=str(dataset / 'data.yaml'), epochs=4, imgsz=416, batch=8,
                device='cpu', workers=0, fliplr=0.0, plots=False, seed=42,
                project=str(root / 'runs'), name='roadiq-yolo26-czech')
    run = Path(model.trainer.save_dir)
    images = sorted((dataset / 'images/test').glob('*.jpg'))
    report = {'test_images': len(images)}
    for key, weights, size in (
        ('previous', root / 'runs/roadiq-full-refinement/weights/best.pt', 512),
        ('yolo26n', run / 'weights/best.pt', 416),
    ):
        report[key] = evaluate(weights, images, size)
    (run / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
