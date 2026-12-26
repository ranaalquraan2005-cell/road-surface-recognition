"""Data preparation, model, evaluation and prediction."""
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

CLASSES = ["cracks", "normal", "pothole"]  # dataset folder names (lower case)
LABELS = {"cracks": "Cracks", "normal": "Normal Road", "pothole": "Potholes"}
FOLDERS = {"train": "training", "val": "validation", "test": "testing"}
IMG_SIZE = 224
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
THRESHOLD = 0.70
SEED = 123


def load_image(source) -> np.ndarray:
    """Read a path or PIL image as a (224, 224, 3) float array; reject bad input."""
    if source is None:
        raise ValueError("No image was provided.")
    try:
        img = source if isinstance(source, Image.Image) else Image.open(source)
        img = img.convert("RGB")
    except (OSError, AttributeError) as error:
        raise ValueError("The file is not a readable image.") from error
    if min(img.size) < 32:
        raise ValueError("The image is too small (minimum 32x32 pixels).")
    return np.asarray(img.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")


def image_hash(path) -> str:
    """Difference hash: resized or re-saved copies usually get the same value."""
    with Image.open(path) as img:
        small = np.asarray(img.convert("L").resize((17, 16)), dtype="int16")
    return hashlib.md5(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(),
                       usedforsecurity=False).hexdigest()


def child(folder, name):
    return next(p for p in folder.iterdir() if p.name.lower() == name)


def find_split_root(data_dir):
    """Locate the folder that holds Training/, Validation/ and Testing/."""
    for folder in [Path(data_dir), *sorted(Path(data_dir).rglob("*"))]:
        names = {p.name.lower() for p in folder.iterdir()} if folder.is_dir() else set()
        if set(FOLDERS.values()) <= names:
            return folder
    raise FileNotFoundError(f"No Training/Validation/Testing folders under {data_dir}")


def split_dataset(data_dir):
    """Keep the dataset's splits and drop duplicate images that cross them."""
    root = find_split_root(data_dir)
    splits, seen = {}, set()
    stats = {"duplicates": 0, "per_class": dict.fromkeys(CLASSES, 0)}
    for part in ("test", "val", "train"):  # test first, so it is never reduced
        splits[part], hashes = [], set()
        for label, name in enumerate(CLASSES):
            files = sorted(p for p in child(child(root, FOLDERS[part]), name).rglob("*")
                           if p.suffix.lower() in EXTENSIONS)
            for path in files:
                key = image_hash(path)
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                hashes.add(key)
                splits[part].append((str(path), label))
                stats["per_class"][name] += 1
        seen |= hashes
    stats["total"] = sum(len(v) for v in splits.values())
    stats["split"] = {k: len(splits[k]) for k in ("train", "val", "test")}
    return splits, stats


def backbone(weights="imagenet"):
    """MobileNetV2 cut in two: a frozen front and a tail that can be fine-tuned."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights)
    cut = base.get_layer("block_13_project_BN").output
    front = tf.keras.Model(base.input, cut)
    tail = tf.keras.Model(cut, base.output)
    front.trainable = tail.trainable = False
    return front, tail


def classifier():
    return tf.keras.Sequential([
        tf.keras.Input((1280,)), tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax")])


def assemble(front, tail, head):
    """Full model: raw pixels in, class probabilities out."""
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = tail(front(x, training=False), training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inputs, head(x))


def build_model(weights="imagenet"):
    front, tail = backbone(weights)
    return assemble(front, tail, classifier())


def evaluate(y_true, y_pred):
    ids = list(range(len(CLASSES)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {"accuracy": float((y_true == y_pred).mean()),
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class": {c: report[c] for c in CLASSES},
            "confusion": confusion_matrix(y_true, y_pred, labels=ids).tolist()}


def predict(model, source):
    pixels = load_image(source)[None]
    start = time.perf_counter()
    probs = model(pixels, training=False).numpy()[0]
    millis = (time.perf_counter() - start) * 1000
    best = int(probs.argmax())
    return {"class": CLASSES[best], "label": LABELS[CLASSES[best]],
            "confidence": float(probs[best]), "ms": millis,
            "uncertain": bool(probs[best] < THRESHOLD)}


def model_path():
    trained = "artifacts/road_model_m3.keras"  # a fresh training run wins
    default = trained if os.path.exists(trained) else "models/road_model_m3.keras"
    return os.environ.get("ROAD_MODEL", default)


def sample_dir():
    return Path(model_path()).parent / "samples"
