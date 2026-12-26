"""Gradio web interface."""
import tensorflow as tf

from road import core


def make_handler(model):
    def handle(image):
        try:
            r = core.predict(model, image)
        except ValueError as error:
            return f"Error: {error}"
        note = "\nLow confidence: please inspect this road manually." if r["uncertain"] else ""
        return (f"Road condition: {r['label']}\nConfidence: {r['confidence']:.1%}\n"
                f"Processing time: {r['ms']:.0f} ms{note}")
    return handle


def build_app(model):
    import gradio as gr  # local UI only; not needed by the cloud app

    return gr.Interface(make_handler(model), gr.Image(type="pil", label="Road image"),
                        gr.Textbox(label="Result", lines=4),
                        title="Road Surface Condition Recognition", api_name="predict")


if __name__ == "__main__":
    build_app(tf.keras.models.load_model(core.model_path())).launch(share=True)
