"""M1.3 functional requirements, checked on the trained model."""
from pathlib import Path

import pytest
import tensorflow as tf

from road import core
from road.app import make_handler

MODEL = Path(core.model_path())
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="trained model not available")


@pytest.fixture(scope="module")
def model():
    return tf.keras.models.load_model(MODEL)


@pytest.mark.parametrize("name", core.CLASSES)
def test_upload_to_result(model, name):
    path = next((MODEL.parent / "samples").glob(f"{name}.*"))
    text = make_handler(model)(str(path))
    assert "Road condition:" in text and "Confidence:" in text


def test_response_time_under_two_seconds(model):
    path = next((MODEL.parent / "samples").glob("normal.*"))
    core.predict(model, path)
    assert core.predict(model, path)["ms"] < 2000
