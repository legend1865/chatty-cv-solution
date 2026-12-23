import csv
import json
import wave
from collections import defaultdict, deque
from itertools import groupby

import cv2
import numpy as np

from vision import MODELS, onnx_encoder

VAD_WINDOWS = (1, 4, 10, 20, 40)
AUDIO_WIDTH = 12 + 2 * len(VAD_WINDOWS)


class SpeechHistory:
    """Consume only complete 32 ms chunks up to the requested timestamp."""

    def __init__(self, audio, rate):
        if rate != 16000:
            raise ValueError("Expected 16 kHz audio")
        self.audio = np.pad(audio.astype(np.float32), (64, 0))
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.position = 0
        self.scores = deque(maxlen=max(VAD_WINDOWS))
        self.net = onnx_encoder("silero-vad.onnx")

    def features(self, time):
        end = min(int(time * 16000), len(self.audio) - 64)
        while self.position + 512 <= end:
            # First 64 samples are context from the preceding chunk.
            chunk = self.audio[None, self.position:self.position + 576]
            score, self.state = self.net.run(None, {
                "input": chunk, "state": self.state, "sr": np.array(16000, np.int64),
            })
            self.scores.append(score.item())
            self.position += 512
        values = np.asarray(self.scores)
        return [values[-k:].mean() if values.size else 0 for k in VAD_WINDOWS]


def audio_features(audio, rate, time):
    features = []
    end = int(rate * time)
    window = int(rate * 0.1)
    frequencies = np.fft.rfftfreq(window, 1 / rate)
    taper = np.hanning(window)
    for offset in range(3):
        stop = max(0, end - offset * window)
        samples = audio[max(0, stop - window):stop]
        samples = np.pad(samples, (window - len(samples), 0))
        power = np.abs(np.fft.rfft(samples * taper)) ** 2 / window
        features.extend(
            np.log1p(100 * power[(frequencies >= low) & (frequencies < high)].sum())
            for low, high in ((75, 300), (300, 900), (900, 2600), (2600, 5000))
        )
    return features


def visual_features(frames, row, extended=False):
    height, width = frames[-1].shape
    x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    left = max(0, min(width - 1, round(x1)))
    right = max(left + 1, min(width, round(x2)))
    top = max(0, min(height - 1, round(y1)))
    bottom = max(top + 1, min(height, round(y2)))
    crops = [
        cv2.resize(frame[top:bottom, left:right], (32, 32)).astype(np.float32)
        for frame in frames
    ]
    differences = np.abs(np.diff(crops, axis=0)) if len(crops) > 1 else np.zeros((1, 32, 32))
    mouth = differences[:, 18:29, 7:25]
    upper = differences[:, 4:16, 5:27]
    appearance = crops[-1][18:29, 7:25]
    motion = mouth.mean()
    features = [
        motion, upper.mean(), motion / (1 + upper.mean()),
        mouth.max(axis=0).mean(), mouth[-1].mean(), mouth.std(),
        appearance.std(), np.abs(np.diff(appearance, axis=0)).mean(),
        np.log1p(max(0, float(row["face_px"]))),
    ]
    if extended:
        structure = crops[-1]
        # Compare local texture after searching for small head translations.
        for previous in (crops[0], crops[-min(2, len(crops))]):
            residuals = []
            for y in (6, 19):
                patch = structure[y:y + 10, 7:25]
                region = previous[y - 3:y + 13, 4:28]
                similarity = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
                residuals.append(1.0 - similarity.max())
            features.extend((*residuals, residuals[1] / (0.02 + residuals[0])))
        for y in (18, 21, 24):
            patch = structure[y:y + 5, 10:22]
            features.extend((patch.std(), np.abs(np.diff(patch, axis=0)).mean()))
        for y in (16, 21, 26):
            band = structure[y:y + 5, 7:25]
            change = differences[:, y:y + 5, 7:25]
            features.extend((band.mean(), band.std(), change.mean(), np.percentile(change, 90)))
        central = appearance[2:9, 3:-3]
        features.extend((np.percentile(central, 10), np.percentile(central, 90), np.max(mouth.mean(axis=(1, 2)))))
    return np.asarray(features, dtype=np.float32)


def track_context(track, peers):
    # Compare recent mouth movement to the other faces and the track's own baseline.
    indices = [2, 6, 9, 10, 11, 13, 14, 16, 18, 20, 23, 27, 31]
    values = np.asarray(track)[:, indices]
    recent = values[-3:].mean(axis=0)
    peak = np.asarray(peers)[:, indices].max(axis=0)
    return np.concatenate((
        recent, recent / (0.01 + peak), values[-1] / (0.01 + peak),
        recent / (0.01 + values.mean(axis=0)),
    ))


def track_dynamics(track):
    # Short-term changes relative to the variability over the whole recent track.
    indices = [0, 1, 2, 6, 7, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 29, 30, 33, 34]
    values = np.asarray(track)[:, indices]
    changes = np.abs(np.diff(values, axis=0)) if len(values) > 1 else np.zeros_like(values)
    return np.concatenate((
        changes[-3:].mean(axis=0), changes[-7:].mean(axis=0),
        values[-5:].std(axis=0) / (values.std(axis=0) + 0.01),
    ))


def lip_features(frames, row, track):
    height, width = frames[-1].shape
    left, top, right, bottom = (round(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
    left = min(max(left, 0), width - 1)
    top = min(max(top, 0), height - 1)
    right = max(left + 1, min(right, width))
    bottom = max(top + 1, min(bottom, height))
    crops = [cv2.resize(frame[top:bottom, left:right], (96, 96)) for frame in frames]
    video = np.stack([crops[0]] * (12 - len(crops)) + crops).astype(np.float32)
    net = onnx_encoder("light-visual.onnx")
    logits = net.run(["logits"], {"video": video})[0]
    scores = logits[:, 1] - logits[:, 0]
    track.append(scores[4:9].mean())
    summary = [np.mean(track), np.mean(list(track)[-3:]), np.std(track), track[-1]]
    return np.concatenate((scores, summary))


def samples(root, variant, extended=False):
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    clips = root / "clips"
    with (root / "faces.csv").open(newline="", encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: (row["clip_id"], float(row["t_s"])))
    for clip, track_rows in groupby(rows, key=lambda row: row["clip_id"]):
        rate = None
        if variant == "av":
            with wave.open(str(clips / f"{clip}.wav"), "rb") as wav:
                rate = wav.getframerate()
                audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") / 32768
            speech = SpeechHistory(audio, rate)
        fps = float(meta["clips"][clip]["fps"])
        video = cv2.VideoCapture(str(clips / f"{clip}.mp4"))
        frames = deque(maxlen=12)
        lip_history = defaultdict(lambda: deque(maxlen=6))
        history = defaultdict(lambda: deque(maxlen=8 if extended else 4))
        baseline = defaultdict(lambda: deque(maxlen=25))
        frame_index = -1
        try:
            for time, detections in groupby(track_rows, key=lambda row: float(row["t_s"])):
                target = round(time * fps)
                # Four extra frames fit inside the allowed 200 ms, including rounding.
                end = min(target + 4, int((time + 0.2) * fps))
                while frame_index < end:
                    ok, frame = video.read()
                    if not ok and (not frames or frame_index < target):
                        raise ValueError(f"{clip}: missing video frame {frame_index + 1}")
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if ok else frames[-1])
                    frame_index += 1
                past = list(frames)[:len(frames) - (end - target)][-5:]
                sound = []
                if rate:
                    sound = audio_features(audio, rate, time) + speech.features(time)
                    sound += speech.features(time + 0.18)
                current = [(row, visual_features(past, row, extended)) for row in detections]
                population = max(visual[2] for _, visual in current)
                for row, visual in current:
                    track = history[row["face_id"]]
                    while track and time - track[0][0] > (1.61 if extended else 0.81):
                        track.popleft()
                    track.append((time, visual))
                    values = np.stack([item[1] for item in track])
                    previous = values.mean(axis=0)
                    if extended:
                        previous = np.concatenate((
                            previous, values.std(axis=0), values[-min(3, len(values))] - visual,
                            [visual[2] / max(population, 1e-6), len(current), len(track)],
                        ))
                    context = []
                    if extended:
                        recent = baseline[row["face_id"]]
                        recent.append(visual)
                        context = np.concatenate((
                            track_dynamics(recent), track_context(recent, [v for _, v in current]),
                        ))
                    lips = lip_features(frames, row, lip_history[row["face_id"]])
                    yield row, np.concatenate((lips, context, visual, previous, sound))
        finally:
            video.release()


def detect(root, variant):
    with np.load(MODELS / f"asd_{variant}.npz") as model:
        parameters = dict(model)
    extended = "trees" in parameters
    cutoff = parameters.get("cutoff", np.array(0.5)).item()
    for row, features in samples(root, variant, extended=extended):
        if extended:
            logit = tree_logit(parameters["trees"], parameters["bias"].item(), features)
        else:
            logit = float(parameters["weights"][0] @ features + parameters["bias"].item())
        score = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
        yield row["clip_id"], row["t_s"], row["face_id"], f"{score:.8f}", int(score >= cutoff)


def tree_logit(trees, bias, features):
    indices = np.arange(len(trees))
    positions = np.zeros(len(trees), dtype=np.intp)
    nodes = trees[indices, positions]
    while not nodes["is_leaf"].all():
        children = np.where(
            features[nodes["feature_idx"]] <= nodes["num_threshold"],
            nodes["left"], nodes["right"],
        )
        positions = np.where(nodes["is_leaf"], positions, children)
        nodes = trees[indices, positions]
    return bias + nodes["value"].sum()
