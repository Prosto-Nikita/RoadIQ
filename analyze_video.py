import argparse
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).parent
BASELINE = ROOT / "runs/roadiq-20261214-095305/weights/best.pt"
PROFILE = ROOT / "data/rdd2022/video-profile.json"


def overlap(a, b, contained=False):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    shared = max(0, right - left) * max(0, bottom - top)
    if not shared:
        return 0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return shared / (min(area_a, area_b) if contained else area_a + area_b - shared)


def road_motion(previous, current, cv2):
    import numpy as np

    height, width = previous.shape
    mask = np.zeros_like(previous)
    mask[height * 53 // 100:height * 91 // 100, width // 8:width * 7 // 8] = 255
    points = cv2.goodFeaturesToTrack(previous, maxCorners=250, qualityLevel=.01, minDistance=6, mask=mask)
    if points is None or len(points) < 12:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    returned, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if returned is None:
        return None
    keep = (status.ravel() > 0) & (valid.ravel() > 0)
    keep &= np.linalg.norm((points - returned).reshape(-1, 2), axis=1) < 1.5
    if keep.sum() < 12:
        return None
    scale = np.array([width, height], dtype=np.float32)
    matrix, inliers = cv2.findHomography(points[keep] / scale, moved[keep] / scale, cv2.RANSAC, .008)
    return matrix if inliers is not None and inliers.sum() >= 10 else None


def project(box, matrix):
    if matrix is None:
        return box
    x1, y1, x2, y2 = box
    corners = []
    for x, y in ((x1, y1), (x1, y2), (x2, y1), (x2, y2)):
        u, v, w = matrix @ (x, y, 1)
        if w <= .1:
            return box
        corners.append((u / w, v / w))
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def center_distance(a, b):
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    width = max(a[2] - a[0], b[2] - b[0], .015)
    height = max(a[3] - a[1], b[3] - b[1], .015)
    return math.hypot(dx / width, dy / height)


def extrapolate(items, frames, now):
    if len(items) < 2:
        return None
    (first, a), (last, b) = items[-2:]
    elapsed = frames[last]["time"] - frames[first]["time"]
    if elapsed <= 0:
        return None
    ahead = (now - frames[last]["time"]) / elapsed
    if ahead > 2:
        return None
    # Predict the center separately from the irregular changes in box edges.
    x1, y1, x2, y2 = a["box"]
    u1, v1, u2, v2 = b["box"]
    dx = ahead * (u1 + u2 - x1 - x2) / 2
    dy = ahead * (v1 + v2 - y1 - y2) / 2
    return u1 + dx, v1 + dy, u2 + dx, v2 + dy


def nearby_repeat(first, second, frames):
    i, a = first
    j, b = second
    if not 0 < frames[j]["time"] - frames[i]["time"] <= .26:
        return False
    if (a["type"] == "D40") != (b["type"] == "D40"):
        return False
    x1, y1, x2, y2 = a["box"]
    u1, v1, u2, v2 = b["box"]
    width = max(x2 - x1, u2 - u1)
    horizontal = min(x2, u2) - max(x1, u1)
    return horizontal >= .48 * width and abs((v1 + v2 - y1 - y2) / 2) <= .075


def same_crack(first, second):
    support = 0
    fragments = 0
    for index in first.keys() & second.keys():
        a = first[index]["box"]
        b = second[index]["box"]
        gap = max(a[0], b[0]) - min(a[2], b[2])
        shared_height = min(a[3], b[3]) - max(a[1], b[1])
        if gap > .015 and shared_height > .25 * min(a[3] - a[1], b[3] - b[1]):
            return False
        iou = overlap(a, b)
        if iou >= .27 and overlap(a, b, contained=True) >= .82:
            support += 2
        elif iou >= .18 and overlap(a, b, contained=True) >= .65:
            support += 1
        if iou >= .065 and overlap(a, b, contained=True) >= .80:
            fragments += 1
    return support >= 2 or fragments >= 2


def dark_edge(gray, box):
    import numpy as np

    height, width = gray.shape
    left, top, right, bottom = (
        max(0, min(limit, round(value * limit)))
        for value, limit in zip(box, (width, height, width, height))
    )
    inner = gray[top:bottom, left:right]
    span = bottom - top
    outside = np.concatenate((
        gray[max(0, top - span):top, left:right].ravel(),
        gray[bottom:bottom + span, left:right].ravel(),
    ))
    if inner.size < 16 or outside.size < 16:
        return 0
    return float(np.median(outside) - np.percentile(inner, 10))


def group_detections(frames, strong_confidence, motions=None):
    tracks = []
    active = []
    for frame_index, frame in enumerate(frames):
        boxes = []
        for box in sorted(frame["boxes"], key=lambda item: -item["confidence"]):
            if box["type"] != "D40" and any(
                other["type"] != "D40" and overlap(other["box"], box["box"]) >= .55
                for other in boxes
            ):
                continue
            boxes.append(box)
        active = [track for track in active if frame["time"] - frames[track["last"]]["time"] <= .4]
        pairs = []
        for i, track in enumerate(active):
            previous = track["items"][-1][1]
            predicted = extrapolate(track["items"], frames, frame["time"])
            track["projected"] = project(track["projected"], motions[frame_index] if motions else None)
            for j, box in enumerate(boxes):
                same_type = previous["type"] == box["type"]
                if not same_type and "D40" in (previous["type"], box["type"]):
                    continue
                iou = overlap(track["projected"], box["box"])
                containment = overlap(track["projected"], box["box"], contained=True)
                distance = min(center_distance(track["projected"], box["box"]),
                               center_distance(previous["box"], box["box"]))
                if same_type and box["type"] == "D40" and predicted is not None:
                    trajectory_distance = center_distance(predicted, box["box"])
                    if trajectory_distance < 1:
                        pairs.append((1 + (1 - trajectory_distance), i, j))
                        continue
                    if trajectory_distance > 1.65:
                        continue
                if iou >= (.15 if same_type else .30) or (iou >= .08 and containment >= .72):
                    pairs.append((iou + (.08 if same_type else 0), i, j))
                elif distance < (.9 if same_type else .6):
                    pairs.append((.12 * (1 - distance), i, j))
        used_tracks = set()
        used_boxes = set()
        for _, i, j in sorted(pairs, reverse=True):
            if i in used_tracks or j in used_boxes:
                continue
            active[i]["items"].append((frame_index, boxes[j]))
            active[i]["last"] = frame_index
            active[i]["projected"] = boxes[j]["box"]
            used_tracks.add(i)
            used_boxes.add(j)
        for j, box in enumerate(boxes):
            if j not in used_boxes:
                track = {"last": frame_index, "items": [(frame_index, box)], "projected": box["box"]}
                active.append(track)
                tracks.append(track)

    confirmed = []
    for track in tracks:
        items = track["items"]
        representative = max(items, key=lambda item: item[1]["confidence"])
        _, best = representative
        if best["type"] == "D40":
            supported = any(box["confidence"] >= max(.40, strong_confidence)
                            and box.get("dark_edge", 0) >= 35 for _, box in items)
            distant = sum(box.get("road_crop", False) and box["box"][3] <= .52
                          and box.get("dark_edge", 0) >= 32 for _, box in items) >= 2
            distant = distant and best["confidence"] >= .22
            if len(items) < 2 or (best["confidence"] < max(.52, strong_confidence) and not (supported or distant)):
                continue
        if len(items) == 1 and best["confidence"] < strong_confidence:
            continue
        confirmed.append((representative, dict(items)))

    merged = []
    for representative, items in sorted(confirmed, key=lambda entry: entry[0][0]):
        match = None
        for earlier, observations in reversed(merged):
            elapsed = frames[representative[0]]["time"] - frames[earlier[0]]["time"]
            both_cracks = representative[1]["type"] != "D40" and earlier[1]["type"] != "D40"
            if elapsed > 1.5:
                break
            if both_cracks and same_crack(observations, items):
                match = observations
                break
            if elapsed > .26:
                continue
            if not nearby_repeat(earlier, representative, frames):
                continue
            shared = observations.keys() & items.keys()
            if any(overlap(observations[i]["box"], items[i]["box"]) < .35 for i in shared):
                continue
            match = observations
            break
        if match is None:
            merged.append((representative, items))
            continue
        for i, box in items.items():
            previous = match.get(i)
            if previous and previous["type"] != "D40" and box["type"] != "D40" and overlap(previous["box"], box["box"]):
                a, b = previous["box"], box["box"]
                preferred = max((previous, box), key=lambda item: item["confidence"])
                match[i] = {**preferred, "box": [min(a[0], b[0]), min(a[1], b[1]),
                                                 max(a[2], b[2]), max(a[3], b[3])]}
            elif previous is None or box["confidence"] > previous["confidence"]:
                match[i] = box

    kept = [[] for _ in frames]
    defects = []
    for _, items in merged:
        index, best = max(items.items(), key=lambda item: item[1]["confidence"])
        defects.append({key: best[key] for key in ("type", "box", "confidence")} |
                       {"time": frames[index]["time"]})
        for frame_index, observation in items.items():
            kept[frame_index].append({"type": best["type"], "box": observation["box"],
                                      "confidence": observation["confidence"]})
    for frame, boxes in zip(frames, kept):
        frame["boxes"] = boxes
        frame["types"] = sorted({box["type"] for box in boxes})
    return {"frames": frames, "defects": sorted(defects, key=lambda item: item["time"])}


def road_crop_detections(frame, model, gray):
    height, width = frame.shape[:2]
    left, top, right, bottom = int(width * .14), int(height * .32), int(width * .86), int(height * .91)
    if right <= left or bottom <= top:
        return []
    result = model.predict(frame[top:bottom, left:right], imgsz=768, conf=.09, device="cpu", verbose=False)[0]
    boxes = []
    for label, score, (x1, y1, x2, y2) in zip(
        result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxyn.tolist()
    ):
        defect_type = result.names[int(label)]
        if defect_type != "D40" and (defect_type != "D20" or score < .43):
            continue
        x_scale, y_scale = right - left, bottom - top
        box = [(left + x1 * x_scale) / width, (top + y1 * y_scale) / height,
               (left + x2 * x_scale) / width, (top + y2 * y_scale) / height]
        edge = dark_edge(gray, box) if defect_type == "D40" else 0
        if defect_type == "D40" and (box[3] > .50 or edge < 32):
            continue
        boxes.append({"type": defect_type, "confidence": round(score, 4), "box": box,
                      "road_crop": True, "dark_edge": edge})
    return boxes


def combine_observations(primary, closer):
    for candidate in closer:
        for i, existing in enumerate(primary):
            pothole = candidate["type"] == "D40"
            if pothole != (existing["type"] == "D40") or overlap(candidate["box"], existing["box"]) < .40:
                continue
            if not pothole and candidate["confidence"] > existing["confidence"]:
                primary[i] = candidate
            elif pothole:
                existing["road_crop"] = True
                existing["dark_edge"] = max(existing["dark_edge"], candidate["dark_edge"])
            break
        else:
            primary.append(candidate)
    return primary


def analyze(path, weights=BASELINE, sample_fps=8, confidence=.15, image_size=512):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/ultralytics"))
    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = YOLO(weights)
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Invalid video frame rate")
    frames = []
    motions = []
    previous_gray = None
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    # Keep the second pass sparse on long inputs so analysis stays practical on CPU.
    crop_every = 1 if 0 < duration <= 30 else 4
    if duration > 60:
        sample_fps = min(sample_fps, 4)
    stride = max(1, round(fps / sample_fps))
    try:
        for index in range(math.ceil(fps * 600) + 1):
            if not capture.grab():
                break
            if index / fps >= 600:
                raise ValueError("Video longer than 10 minutes")
            final_frame = index == frame_count - 1
            if index % stride and not final_frame:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("Could not decode sampled frame")
            full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(full_gray, (480, 270), interpolation=cv2.INTER_AREA)
            motions.append(road_motion(previous_gray, gray, cv2) if previous_gray is not None else None)
            previous_gray = gray
            result = model.predict(frame, imgsz=image_size, conf=confidence, device="cpu", verbose=False)[0]
            observation = {
                "time": round(index / fps, 3),
                "boxes": [
                    {"type": result.names[int(label)], "confidence": round(score, 4),
                     "box": [round(value, 5) for value in rect],
                     "dark_edge": dark_edge(full_gray, rect) if result.names[int(label)] == "D40"
                     and score >= .40 else 0}
                    for label, score, rect in zip(
                        result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxyn.tolist())
                ],
            }
            if len(frames) % crop_every == 0 or final_frame:
                observation["boxes"] = combine_observations(
                    observation["boxes"], road_crop_detections(frame, model, full_gray),
                )
            frames.append(observation)
    finally:
        capture.release()
    if not frames:
        raise ValueError("No readable frames")
    return group_detections(frames, max(.25, confidence), motions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.is_file() else {}
    weights = args.weights or ROOT / profile.get("weights", BASELINE)
    print(json.dumps(analyze(
        args.video, weights, confidence=profile.get("confidence", .15), image_size=profile.get("image_size", 512),
    )), flush=True)
