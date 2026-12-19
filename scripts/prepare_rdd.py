"""Convert the labelled RDD2022 images to Ultralytics YOLO format."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("D00", "D10", "D20", "D40")
SPLITS = ("train", "val", "test")
BOUNDARY_GAP = 5


def labelled_members(archive):
    images = {}
    annotations = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        parts = tuple(part.lower() for part in path.parts)
        if "train" not in parts or parts[0] == "__macosx" or path.name.startswith("."):
            continue
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            images[path.stem] = member
        if path.suffix.lower() == ".xml":
            annotations[path.stem] = member
    names = sorted(images.keys() & annotations.keys())
    return [(name, images[name], annotations[name]) for name in names]


def read_labels(xml, size):
    width, height = size
    source = ElementTree.fromstring(xml)
    if source.tag != "annotation":
        raise ValueError("Ожидался файл разметки Pascal VOC.")
    if (int(source.findtext("size/width", str(width))), int(source.findtext("size/height", str(height)))) != size:
        raise ValueError("Размер в XML не соответствует изображению.")
    boxes = []
    counts = Counter()
    for obj in source.findall("object"):
        label = obj.findtext("name", "").strip()
        if label not in CLASSES:
            continue
        left, top, right, bottom = (float(obj.findtext(f"bndbox/{key}", "nan"))
                                    for key in ("xmin", "ymin", "xmax", "ymax"))
        left, right = max(left, 0), min(right, width)
        top, bottom = max(top, 0), min(bottom, height)
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            continue
        values = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                  (right - left) / width, (bottom - top) / height)
        boxes.append(f"{CLASSES.index(label)} " + " ".join(f"{value:.8f}" for value in values))
        counts[label] += 1
    return "\n".join(boxes) + ("\n" if boxes else ""), counts


def prepare_archive(path, target, stats, seen):
    country = path.stem.removeprefix("RDD2022_")
    audit = Counter()
    with ZipFile(path) as archive:
        samples = labelled_members(archive)
        audit["xml_image_pairs"] = len(samples)
        if len(samples) < 100:
            raise ValueError(f"{path.name}: найдено слишком мало пар JPEG/XML.")
        mid, end = int(.70 * len(samples)), int(.85 * len(samples))
        sections = (samples[:mid - BOUNDARY_GAP], samples[mid + BOUNDARY_GAP:end - BOUNDARY_GAP],
                    samples[end + BOUNDARY_GAP:])
        audit["boundary_gap"] = len(samples) - sum(map(len, sections))
        for split, section in zip(SPLITS, sections):
            for name, image, xml in section:
                try:
                    data = archive.read(image)
                    with Image.open(BytesIO(data)) as decoded:
                        size = decoded.size
                        decoded.verify()
                    labels, counts = read_labels(archive.read(xml), size)
                except (UnidentifiedImageError, OSError, ElementTree.ParseError, ValueError):
                    audit["invalid_pairs"] += 1
                    continue
                digest = sha256(data).digest()
                if digest in seen:
                    audit["duplicate_images"] += 1
                    continue
                seen.add(digest)
                stem = f"{country}-{name}"
                (target / "images" / split / f"{stem}.jpg").write_bytes(data)
                (target / "labels" / split / f"{stem}.txt").write_text(labels, encoding="utf-8")
                stats[split]["boxes"].update(counts)
                stats[split]["images"] += 1
                stats[split]["without_target_boxes"] += int(not labels)
    return audit


def prepare(archives, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Папка уже существует: {output}. Укажите новый --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {split: {"images": 0, "without_target_boxes": 0, "boxes": Counter()} for split in SPLITS}
    seen = set()
    with TemporaryDirectory(prefix="rdd-build-", dir=output.parent) as temp:
        ready = Path(temp) / "prepared"
        for kind in ("images", "labels"):
            for split in SPLITS:
                (ready / kind / split).mkdir(parents=True)
        audit = {archive.name: prepare_archive(archive, ready, stats, seen) for archive in archives}
        for split, details in stats.items():
            missing = set(CLASSES) - details["boxes"].keys()
            if missing:
                raise ValueError(f"{split}: отсутствуют классы {', '.join(sorted(missing))}.")
        # JSON strings are valid YAML scalars and handle paths with spaces and Unicode.
        config = f"path: {json.dumps(output.as_posix(), ensure_ascii=False)}\n"
        config += "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
        config += "".join(f"  {index}: {class_id}\n" for index, class_id in enumerate(CLASSES))
        (ready / "data.yaml").write_text(config, encoding="utf-8")
        report = json.dumps({"splits": stats, "sources": audit}, ensure_ascii=False, indent=2)
        (ready / "manifest.json").write_text(report + "\n", encoding="utf-8")
        ready.rename(output)
    return report


def main():
    base = ROOT / "data" / "rdd2022"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, default=base / "yolo")
    args = parser.parse_args()
    archives = args.archives or sorted((base / "raw").glob("RDD2022_*.zip"))
    if not archives:
        parser.error("В data/rdd2022/raw нет архивов. Запустите download_rdd.py.")
    stats = prepare(archives, args.output)
    print(stats)


if __name__ == "__main__":
    main()
