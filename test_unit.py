import numpy as np
import pytest
from PIL import Image

from road import core


def make_data(root):
    rng = np.random.default_rng(0)
    for part in ("Training", "Validation", "Testing"):
        for name in core.CLASSES:
            folder = root / part / name.title()
            folder.mkdir(parents=True)
            for i in range(5):
                pixels = rng.integers(0, 255, (64, 64, 3), dtype="uint8")
                Image.fromarray(pixels).save(folder / f"{i}.png")
    leaked = root / "Testing" / "Cracks" / "0.png"
    Image.open(leaked).save(root / "Training" / "Cracks" / "leaked.png")


def test_image_is_resized_to_rgb():
    assert core.load_image(Image.new("L", (500, 300))).shape == (224, 224, 3)


@pytest.mark.parametrize("bad", [None, Image.new("RGB", (10, 10)), "missing.jpg"])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        core.load_image(bad)


def test_text_file_is_rejected(tmp_path):
    path = tmp_path / "fake.jpg"
    path.write_text("not an image")
    with pytest.raises(ValueError):
        core.load_image(path)


def test_split_has_no_leakage(tmp_path):
    make_data(tmp_path)
    splits, stats = core.split_dataset(tmp_path)
    hashes = [{core.image_hash(p) for p, _ in part} for part in splits.values()]
    assert not (hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
    assert stats["duplicates"] == 1
    assert stats["split"] == {"train": 15, "val": 15, "test": 15}
