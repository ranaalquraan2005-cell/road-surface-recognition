from PIL import Image

from road import core
from road.app import make_handler


def test_pipeline_returns_valid_prediction():
    model = core.build_model(weights=None)
    result = core.predict(model, Image.new("RGB", (640, 480), "gray"))
    assert result["class"] in core.CLASSES
    assert 0 <= result["confidence"] <= 1


def test_interface_handles_errors():
    assert make_handler(None)(None).startswith("Error")
