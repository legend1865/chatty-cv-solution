import argparse
import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from speaker import samples
from vision import MODELS, image_features, object_features, object_match, read_image


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fit(name, features, labels):
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)
    classifier.fit(scaler.transform(features), labels)
    weights = classifier.coef_ / scaler.scale_
    np.savez_compressed(
        MODELS / f"{name}.npz", weights=weights.astype(np.float32),
        bias=(classifier.intercept_ - weights @ scaler.mean_).astype(np.float32),
        classes=classifier.classes_,
    )


def train_images(data, task, field):
    dev = data / task / "dev"
    features, labels = [], []
    for row in rows(dev / "labels.csv"):
        image = read_image(dev / "input" / "img" / f'{row["id"]}.jpg')
        features.extend((image_features(image), image_features(image[:, ::-1])))
        labels.extend((row[field], row[field]))
    fit(task, np.stack(features), np.array(labels))


def train_asd(data):
    dev = data / "asd" / "dev"
    key = lambda row: (row["clip_id"], float(row["t_s"]), row["face_id"])
    truth = {key(row): int(row["speaking"]) for row in rows(dev / "faces.csv")}
    features, labels = [], []
    for row, feature in samples(dev / "input", "av"):
        features.append(feature)
        labels.append(truth[key(row)])
    features = np.stack(features)
    fit("asd_av", features, labels)
    fit("asd_v", features[:, :-12], labels)


def train_teach(data):
    dev = data / "teach" / "dev"
    root = dev / "input"
    labels = sorted(path.name for path in (root / "train").iterdir() if path.is_dir())
    examples = np.stack([
        [object_features(read_image(path)) for path in sorted((root / "train" / label).glob("*.jpg"))]
        for label in labels
    ])
    results = [
        object_match(examples, object_features(read_image(root / "img" / f'{row["id"]}.jpg')))
        for row in rows(dev / "labels.csv")
    ]
    truth = np.array([row["label"] for row in rows(dev / "labels.csv")])
    closest, similarity, gap = np.array(results).T
    guesses = np.array(labels)[closest.astype(int)]
    known = truth != "unknown"
    best = (-np.inf, 0, 0)
    for threshold in np.linspace(0.35, 0.9, 56):
        for margin in np.linspace(0, 0.12, 31):
            accepted = (similarity >= threshold) & (gap >= margin)
            known_accuracy = (accepted[known] & (guesses[known] == truth[known])).mean()
            false_accept = accepted[~known].mean()
            candidate = (known_accuracy - false_accept, threshold, margin)
            best = max(best, candidate)
    np.savez_compressed(MODELS / "teach.npz", threshold=best[1], margin=best[2])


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
