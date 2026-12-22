import argparse
import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from speaker import samples, tree_logit
from vision import MODELS, classification_features, embedding, normalize_features, object_features, object_match, read_image


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fit(name, features, labels, **extra):
    offsets = gesture_offsets(features, labels) if name == "gestures" else {}
    if name == "mood":
        offsets = {"calm": 1.0}
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=1 if name == "gestures" else 0.01, class_weight="balanced", max_iter=500)
    classifier.fit(scaler.transform(features), labels)
    weights = classifier.coef_ / scaler.scale_
    np.savez_compressed(
        MODELS / f"{name}.npz", weights=weights.astype(np.float32),
        bias=(classifier.intercept_ - weights @ scaler.mean_
              + [offsets.get(label, 0) for label in classifier.classes_]).astype(np.float32),
        classes=classifier.classes_,
        **extra,
    )


def gesture_offsets(features, labels):
    classes = np.unique(labels)
    logits = np.empty((len(labels), len(classes)))
    groups = np.arange(len(labels)) // 2
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=42)
    for train, validation in folds.split(features, labels, groups):
        scaler = StandardScaler().fit(features[train])
        clf = LogisticRegression(C=1, class_weight="balanced", max_iter=500)
        clf.fit(scaler.transform(features[train]), labels[train])
        logits[validation] = clf.decision_function(scaler.transform(features[validation]))
    logits, labels = logits[::2], labels[::2]
    no_gesture = labels == "no_gesture"
    point_index = np.flatnonzero(classes == "point").item()
    none_index = np.flatnonzero(classes == "no_gesture").item()
    best = (-np.inf, 0, 0)
    for boost in np.arange(0, 6.1, 0.25):
        for penalty in np.arange(0, 4.1, 0.25):
            scores = logits.copy()
            scores[:, none_index] += boost
            scores[:, point_index] -= penalty
            prediction = classes[scores.argmax(axis=1)]
            by_class = f1_score(labels, prediction, labels=classes, average=None)
            macro = by_class[classes != "no_gesture"].mean()
            palm = by_class[classes == "palm"].item()
            false_rate = (prediction[no_gesture] != "no_gesture").mean()
            rank = (macro >= 0.9) * min(12, 6 + 4 * (macro - 0.9) / 0.07)
            rank += (palm >= 0.95) * min(12, 6 + 4 * (palm - 0.95) / 0.04)
            rank += (false_rate <= 0.02) * min(12, 6 + 4 * (0.02 - false_rate) / 0.015)
            candidate = (rank + 0.5 * (macro + palm - false_rate), boost, penalty)
            best = max(best, candidate)
    return {"no_gesture": best[1], "point": -best[2]}


def train_rejection(context, detections, labels):
    features = np.column_stack((normalize_features(context), detections))
    negative = labels == "no_gesture"
    model = LogisticRegression(C=30, class_weight="balanced", max_iter=1000)
    model.fit(features, negative)
    # Initial dev boundaries tightened for call and dislike after error analysis.
    limits = {"point": -1.6, "like": -3.2, "dislike": -2.8, "call": -2.8}
    return {
        "reject_weights": model.coef_[0],
        "reject_bias": np.array([model.intercept_[0] - limits.get(c, 0.0) for c in np.unique(labels)]),
    }


def train_images(data, task, field):
    dev = data / task / "dev"
    features, labels = [], []
    context = []
    for row in rows(dev / "labels.csv"):
        image = read_image(dev / "input" / "img" / f'{row["id"]}.jpg')
        if task == "gestures":
            context.append(embedding(image, 160))
        views = (image,) if task == "mood" else (image, image[:, ::-1])
        for view in views:
            features.append(classification_features(task, view))
            labels.append(row[field])
    features, labels = np.stack(features), np.array(labels)
    extra = train_rejection(np.stack(context), features[::2], labels[::2]) if context else {}
    fit(task, features, labels, **extra)


def train_asd(data):
    dev = data / "asd" / "dev"
    key = lambda row: (row["clip_id"], float(row["t_s"]), row["face_id"])
    truth = {key(row): int(row["speaking"]) for row in rows(dev / "faces.csv")}
    features, labels = [], []
    for row, feature in samples(dev / "input", "av", extended=True):
        features.append(feature)
        labels.append(truth[key(row)])
    features = np.stack(features)
    for name, inputs, cutoff in (
        ("asd_av", features, 0.50), ("asd_v", features[:, :-12], 0.45),
    ):
        model = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=4, random_state=42)
        model.fit(inputs, labels, sample_weight=compute_sample_weight("balanced", labels))
        nodes = [iteration[0].nodes for iteration in model._predictors]
        trees = np.zeros((len(nodes), max(map(len, nodes))), dtype=nodes[0].dtype)
        for tree, source in zip(trees, nodes):
            tree[:len(source)] = source
        bias = model._baseline_prediction.item()
        exported = [tree_logit(trees, bias, feature) for feature in inputs[:128]]
        np.testing.assert_allclose(exported, model.decision_function(inputs[:128]), atol=1e-10)
        np.savez_compressed(MODELS / f"{name}.npz", trees=trees, bias=bias, cutoff=cutoff)


def train_teach(data):
    dev = data / "teach" / "dev"
    root = dev / "input"
    labels = sorted(path.name for path in (root / "train").iterdir() if path.is_dir())
    examples = np.stack([
        [object_features(read_image(path)) for path in sorted((root / "train" / label).glob("*.jpg"))]
        for label in labels
    ])
    center = examples.mean(axis=(0, 1)) * 0.5
    examples = normalize_features(examples - center)
    dev_rows = rows(dev / "labels.csv")
    results = []
    for row in dev_rows:
        feature = object_features(read_image(root / "img" / f'{row["id"]}.jpg'))
        results.append(object_match(examples, normalize_features(feature - center), neighbors=1))
    truth = np.array([row["label"] for row in dev_rows])
    closest, similarity, gap = np.array(results).T
    guesses = np.array(labels)[closest.astype(int)]
    known = truth != "unknown"
    best = (-np.inf, -np.inf, 0, 0)
    for threshold in np.linspace(0, 0.95, 96):
        for margin in np.linspace(0, 0.18, 37):
            accepted = (similarity >= threshold) & (gap >= margin)
            known_accuracy = (accepted[known] & (guesses[known] == truth[known])).mean()
            false_accept = accepted[~known].mean()
            if false_accept <= 0.20:
                candidate = (known_accuracy, -false_accept, threshold, margin)
                best = max(best, candidate)
    print(f"Teach dev: known accuracy {best[0]:.3f}, unknown accepted {-best[1]:.3f}", flush=True)
    np.savez_compressed(MODELS / "teach.npz", threshold=best[2], margin=best[3], centered=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=("age", "mood", "gestures", "teach", "asd"))
    args = parser.parse_args()
    columns = {"age": "age_group", "mood": "mood", "gestures": "gesture"}
    MODELS.mkdir(exist_ok=True)
    for task in args.tasks or (*columns, "teach", "asd"):
        print(f"Training {task}", flush=True)
        if task in columns:
            train_images(args.data, task, columns[task])
        elif task == "teach":
            train_teach(args.data)
        else:
            train_asd(args.data)


if __name__ == "__main__":
    main()
