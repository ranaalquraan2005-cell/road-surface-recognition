"""End to end: upload an image to the running web server and read the answer."""
import pytest
import tensorflow as tf
from gradio_client import Client, handle_file

from road import core
from road.app import build_app


@pytest.fixture(scope="module")
def client():
    app = build_app(tf.keras.models.load_model(core.model_path()))
    _, url, _ = app.launch(prevent_thread_lock=True, share=False)
    yield Client(url, verbose=False)
    app.close()


def test_upload_through_web_server(client):
    path = next(core.sample_dir().glob("normal.*"))
    answer = client.predict(handle_file(str(path)), api_name="/predict")
    assert "Road condition:" in answer
