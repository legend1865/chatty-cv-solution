import csv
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
        features = image_features(read_image(path))
        yield path.stem, classes[(weights @ features + bias).argmax()]


def object_features(image):
    # Focus on the held object and retain coarse spatial color information.
    height, width = image.shape[:2]
    crop = image[height // 6 : height * 5 // 6, width // 5 : width * 4 // 5]
    crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    regions = [hsv, hsv[32:96, 32:96], hsv[:64], hsv[64:]]
    histograms = []
    for region in regions:
        hist = cv2.calcHist([region], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        histograms.append(np.sqrt(hist.ravel() / hist.sum()))
    color = np.concatenate(histograms) / np.sqrt(len(regions))
    shape = HOG.compute(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64))).ravel()
    return np.concatenate((color * 0.9, shape * (0.44 / max(np.linalg.norm(shape), 1e-6))))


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
