"""Train the M2 baseline and the M3 improved model on the same split."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from road import core


def plot_confusion(matrix, path):
    plt.figure(figsize=(5, 4.2))
    plt.imshow(matrix, cmap="Blues")
    top = np.max(matrix)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            plt.text(j, i, value, ha="center", va="center", fontsize=14,
                     color="white" if value > top / 2 else "black")
    names = [core.LABELS[c] for c in core.CLASSES]
    plt.xticks(range(3), names)
    plt.yticks(range(3), names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def extract(splits, front, cache):
    """Run the frozen front once per image and keep the result on disk (resumable)."""
    for part, items in splits.items():
        for flip in ([False, True] if part == "train" else [False]):
            name = part + ("_aug" if flip else "")
            for start in range(0, len(items), 256):
                file = cache / f"{name}_{start:05d}.npy"
                if file.exists():
                    continue
                batch = np.stack([core.load_image(p) for p, _ in items[start:start + 256]])
                if flip:  # augmentation: mirror plus random brightness
                    rng = np.random.default_rng(core.SEED + start)
                    gain = rng.uniform(0.8, 1.2, (len(batch), 1, 1, 1))
                    batch = np.clip(batch[:, :, ::-1] * gain, 0, 255)
                feats = front.predict(batch / 127.5 - 1, batch_size=32, verbose=0)
                np.save(file, feats.astype("float16"))
                print("cached", file.name, flush=True)


def load(cache, name):
    files = sorted(cache.glob(f"{name}_[0-9]*.npy"))
    return np.concatenate([np.load(f) for f in files])


def pool(tail, x):
    return np.concatenate([tail(x[i:i + 64].astype("float32"), training=False).numpy()
                           .mean(axis=(1, 2)) for i in range(0, len(x), 64)])


def fit(model, x, y, val, epochs, rate):
    model.compile(tf.keras.optimizers.Adam(rate),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(x, y, validation_data=val, epochs=epochs, batch_size=32,
              callbacks=[stop], verbose=2)


def fine_tune(model, x, y, val, epochs, cache):
    """One checkpoint per epoch so training can resume; keep the lowest val loss."""
    model.compile(tf.keras.optimizers.Adam(1e-5),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    losses = []
    for epoch in range(epochs):
        ckpt = cache / f"tune_{epoch}.weights.h5"
        note = ckpt.with_suffix(".json")
        if note.exists():
            model.load_weights(ckpt)
        else:
            model.fit(x, y, epochs=1, batch_size=32, verbose=2)
            model.save_weights(ckpt)
            loss = model.evaluate(*val, batch_size=32, verbose=0, return_dict=True)["loss"]
            note.write_text(json.dumps(loss))
        losses.append(json.loads(note.read_text()))
        print(f"epoch {epoch + 1}: val_loss={losses[-1]:.4f}", flush=True)
    model.load_weights(cache / f"tune_{int(np.argmin(losses))}.weights.h5")


def main(args):
    tf.keras.utils.set_random_seed(core.SEED)
    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    weights = None if args.weights == "none" else args.weights
    splits, stats = core.split_dataset(args.data)
    y = {k: np.array([label for _, label in v]) for k, v in splits.items()}
    front, tail = core.backbone(weights)
    extract(splits, front, cache)
    if args.cache_only:
        return
    val = load(cache, "val")
    test = load(cache, "test")

    # M2 design: frozen MobileNetV2 + new classifier
    baseline = core.classifier()
    pooled = pool(tail, load(cache, "train"))
    pooled_val = pool(tail, val)
    fit(baseline, pooled, y["train"], (pooled_val, y["val"]), args.epochs, 1e-3)
    base_val = baseline.evaluate(pooled_val, y["val"], verbose=0, return_dict=True)
    base_test = baseline.predict(pool(tail, test), verbose=0).argmax(axis=1)

    # M3: augmented data, then fine-tune the last blocks
    head = core.classifier()
    head.set_weights(baseline.get_weights())
    tail.trainable = True
    tuned = tf.keras.Sequential([
        tf.keras.Input(val.shape[1:]), tail, tf.keras.layers.GlobalAveragePooling2D(), head])
    for layer in tail.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    x = np.concatenate([load(cache, "train"), load(cache, "train_aug")])
    fine_tune(tuned, x, np.concatenate([y["train"]] * 2), (val, y["val"]), args.epochs, cache)
    new_val = tuned.evaluate(val, y["val"], batch_size=32, verbose=0, return_dict=True)
    new_test = tuned.predict(test, batch_size=32, verbose=0).argmax(axis=1)

    scores = {"baseline": base_val, "improved": new_val}
    chosen = min(scores, key=lambda k: scores[k]["loss"])  # never chosen on test data
    if chosen == "baseline":
        _, tail = core.backbone(weights)
        head = baseline
    best = core.assemble(front, tail, head)
    best.save(out / "road_model_m3.keras")

    results = {"data": stats, "chosen": chosen,
               "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
               "val": {k: v["accuracy"] for k, v in scores.items()},
               "test": {"baseline": core.evaluate(y["test"], base_test),
                        "improved": core.evaluate(y["test"], new_test)}}
    core.predict(best, splits["test"][0][0])  # warm-up
    times, unsure, wrong = [], 0, 0
    for path, label in splits["test"]:  # end to end, one image at a time
        result = core.predict(best, path)
        times.append(result["ms"])
        unsure += result["uncertain"]
        wrong += result["class"] != core.CLASSES[label]
    results["latency_ms"] = float(np.median(times))
    results["uncertain"] = unsure
    results["end_to_end_accuracy"] = 1 - wrong / len(times)

    samples = out / "samples"
    shutil.rmtree(samples, ignore_errors=True)
    samples.mkdir()
    for label, name in enumerate(core.CLASSES):
        first = next(p for p, v in splits["test"] if v == label)
        shutil.copy(first, samples / f"{name}{Path(first).suffix.lower()}")
    plot_confusion(results["test"][chosen]["confusion"], out / "confusion.png")
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--weights", default="imagenet")
    parser.add_argument("--cache-only", action="store_true")
    main(parser.parse_args())
