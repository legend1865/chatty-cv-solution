import csv
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
MODELS = Path(__file__).resolve().parent / "models"
HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def read_image(path):
    # imdecode also supports Windows paths containing non-ASCII characters.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def image_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    pixels = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate((HOG.compute(gray).ravel(), pixels.ravel() / 255)).astype(np.float32)


def classify(task, root):
    with np.load(MODELS / f"{task}.npz") as model:
        weights = model["weights"]
        bias = model["bias"]
        classes = model["classes"]
    for path in sorted((root / "img").glob("*.jpg")):
        features = classification_features(task, read_image(path))
        yield path.stem, classes[(weights @ features + bias).argmax()]


def classification_features(task, image):
    return object_features(image) if task == "gestures" else image_features(image)


def object_features(image):
    net = object_encoder()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    features = []
    for view, weight in ((image, 0.75), (object_crop(image), 0.25)):
        rgb = cv2.cvtColor(cv2.resize(view, (224, 224)), cv2.COLOR_BGR2RGB)
        normalized = (rgb.astype(np.float32) / 255 - mean) / std
        net.setInput(normalized.transpose(2, 0, 1)[None])
        values = net.forward("onnx_node!GlobalAveragePool_97").ravel()
        features.append(values * (np.sqrt(weight) / max(np.linalg.norm(values), 1e-8)))
    return np.concatenate(features)


@lru_cache(maxsize=1)
def object_encoder():
    return cv2.dnn.readNetFromONNX((MODELS / "mobilenetv2-12.onnx").read_bytes())


def object_crop(image):
    frame = cv2.resize(image, (192, 144), interpolation=cv2.INTER_AREA)
    chroma = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(chroma, (35, 136, 76), (255, 180, 130))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    center_x, center_y = 96, 72
    if count > 1:
        component = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        y, x = np.where(labels == component)
        if 110 <= len(x) <= 4600:
            distance = (x - center_x) ** 2 + (y - center_y) ** 2
            tip = distance <= np.percentile(distance, 14)
            center_x = int(np.clip(x[tip].mean(), 36, 156))
            center_y = int(np.clip(y[tip].mean(), 36, 108))
    return cv2.resize(frame[center_y - 36:center_y + 36, center_x - 36:center_x + 36], (128, 128))


def recognize(root):
    labels = sorted(path.name for path in (root / "train").iterdir() if path.is_dir())
    examples = np.stack([
        [object_features(read_image(path)) for path in sorted((root / "train" / label).glob("*.jpg"))]
        for label in labels
    ])
    with np.load(MODELS / "teach.npz") as model:
        threshold = model["threshold"].item()
        margin = model["margin"].item()
    for path in sorted((root / "img").glob("*.jpg")):
        best, similarity, gap = object_match(examples, object_features(read_image(path)))
        yield path.stem, labels[best] if similarity >= threshold and gap >= margin else "unknown"


def object_match(examples, feature):
    scores = np.sort(examples @ feature, axis=1)[:, -2:].mean(axis=1)
    best, second = np.argsort(scores)[-2:][::-1]
    return best, scores[best], scores[best] - scores[second]
