import csv
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
MODELS = Path(__file__).resolve().parent / "models"
CALM_BONUS = 0.45
MOOD_NEIGHBORS = 50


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


def age_features(image):
    net = onnx_encoder("fairface-int8.onnx")
    mean = np.array([0.485, 0.456, 0.406], np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[None, :, None, None]
    h, w = image.shape[:2]
    a, b = int(h * 0.07), int(w * 0.07)
    rgb = cv2.dnn.blobFromImage(image[a:h-a, b:w-b], 1 / 255, (128, 128), swapRB=True)
    scores = net.run(None, {"input": (rgb - mean) / std})[0][0, -9:]
    return scores - scores.mean()


def classify(task, root):
    with np.load(MODELS / f"{task}.npz") as archive:
        model = dict(archive)
    if task == "mood":
        yield from classify_mood(root, model)
        return
    for path in sorted((root / "img").glob("*.jpg")):
        image = read_image(path)
        if task == "age":
            logits = model["weights"] @ age_features(image) + model["bias"]
            yield path.stem, model["classes"][logits.argmax()]
            continue
        features = gesture_features(image)
        index = (model["weights"] @ features + model["bias"]).argmax()
        label = model["classes"][index]
        if label != "no_gesture":
            context = np.concatenate((normalize_features(embedding(image, 160)), features))
            if model["reject_weights"] @ context + model["reject_bias"][index] >= 0:
                label = "no_gesture"
        yield path.stem, label


def mood_labels(model, features):
    x = (features - model["mean"]) / model["scale"]
    distances = model["norms"] + (x ** 2).sum(axis=1, keepdims=True) - 2 * (x @ model["vectors"].T)
    kernel = np.exp(-model["gamma"] * np.maximum(distances, 0))
    margins = kernel @ model["dual"].T + model["bias"]
    # Favor calm in close pairwise decisions (grouped dev validation).
    shift = CALM_BONUS * (model["classes"] == "calm")
    margins += shift[model["left"]] - shift[model["right"]]
    winners = np.where(margins > 0, model["left"], model["right"])
    return model["classes"][[np.bincount(row).argmax() for row in winners]]


def expression_features(image, margin=0.13):
    h, w = image.shape[:2]
    a, b = int(h * margin), int(w * margin)
    crop = image[a:h-a, b:w-b]
    net = expression_encoder()
    net.setInput(cv2.dnn.blobFromImage(
        crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True
    ))
    spatial, deep, final = net.forward([
        "onnx_node_output_0!473", "onnx_node_output_0!476", "onnx_node_output_0!481",
    ])
    features = np.concatenate((
        final[0], deep[0].mean((1, 2)), spatial[0].mean((1, 2)),
        spatial[0].std((1, 2)), spatial[0, :, 3:, :].mean((1, 2)),
    ))
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64))
    style = cv2.resize(cv2.equalizeHist(gray), (20, 20)).ravel().astype(np.float32)
    return features, style


def expression_offsets(reference, styles):
    # Subtract a local appearance baseline, keeping the global feature mean.
    offsets = np.zeros_like(reference)
    if len(reference) <= MOOD_NEIGHBORS:
        return offsets
    styles = normalize_features(styles - styles.mean(axis=1, keepdims=True))
    center = reference.mean(axis=0)
    for start in range(0, len(styles), 64):
        scores = styles[start:start + 64] @ styles.T
        nearest = np.argpartition(-scores, MOOD_NEIGHBORS - 1, axis=1)[:, :MOOD_NEIGHBORS]
        offsets[start:start + len(scores)] = 0.75 * (reference[nearest].mean(axis=1) - center)
    return offsets


def classify_mood(root, model):
    paths = sorted((root / "img").glob("*.jpg"))
    if not paths:
        return
    features, styles = zip(*(expression_features(read_image(p)) for p in paths))
    features = np.stack(features)
    features -= expression_offsets(features, np.stack(styles))
    for start in range(0, len(paths), 64):
        labels = mood_labels(model, features[start:start + 64])
        for path, label in zip(paths[start:start + 64], labels):
            yield path.stem, label


@lru_cache(maxsize=1)
def expression_encoder():
    return cv2.dnn.readNetFromONNX((MODELS / "fer.onnx").read_bytes())


def gesture_features(image):
    rgb = cv2.cvtColor(cv2.resize(image, (256, 192)), cv2.COLOR_BGR2RGB)
    inputs = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
    predictions = onnx_encoder("hagrid-yolox.onnx").run(None, {"input": inputs})[0][0]
    return (predictions[:, 4:5] * predictions[:, 5:]).max(axis=0)


@lru_cache(maxsize=1)
def onnx_encoder(filename):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        (MODELS / filename).read_bytes(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def object_features(image):
    features = []
    for view, weight in ((image, 0.75), (object_crop(image), 0.25)):
        values = embedding(view, 224)
        features.append(values * (np.sqrt(weight) / max(np.linalg.norm(values), 1e-8)))
    return np.concatenate(features)


def embedding(image, size):
    net = object_encoder()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = cv2.cvtColor(cv2.resize(image, (size, size)), cv2.COLOR_BGR2RGB)
    normalized = (rgb.astype(np.float32) / 255 - mean) / std
    net.setInput(normalized.transpose(2, 0, 1)[None])
    return net.forward("onnx_node!GlobalAveragePool_97").ravel()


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
    center = examples.mean(axis=(0, 1)) * 0.5
    examples = normalize_features(examples - center)
    for path in sorted((root / "img").glob("*.jpg")):
        feature = normalize_features(object_features(read_image(path)) - center)
        best, score = object_match(examples, feature)
        yield path.stem, labels[best] if score >= threshold else "unknown"


def normalize_features(features):
    return features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-8)


def object_match(examples, feature):
    scores = np.sort(examples @ feature, axis=1)[:, -2:].mean(axis=1)
    best, second = np.argsort(scores)[-2:][::-1]
    gap = scores[best] - scores[second]
    return best, 0.25 * scores[best] + 0.75 * gap
