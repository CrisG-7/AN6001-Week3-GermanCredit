"""AN6001 German credit demonstration. Start with python app.py."""
import os
from pathlib import Path
from math import isfinite

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import pandas as pd

# This is the fixed model generated alongside this app by train.py.
model = joblib.load(Path(__file__).resolve().with_name("creditability_model.joblib"))


def predict(age, credit_amount):
    """Return the predicted class and the score for class 1."""
    try:
        a, amt = float(age), float(credit_amount)
    except (TypeError, ValueError):
        return "Enter an age and a credit amount.", "—"
    if not (isfinite(a) and 19 <= a <= 75 and a.is_integer()):
        return "Enter a whole age from 19 to 75.", "—"
    if not (isfinite(amt) and 250 <= amt <= 18424):
        return "Enter a credit amount from 250 to 18,424.", "—"
    row = pd.DataFrame([[int(a), amt]], columns=["Age", "Credit Amount"])
    label = int(model.predict(row)[0])
    score = model.predict_proba(row)[0, list(model.classes_).index(1)]
    return ("Good credit (1)" if label == 1 else "Bad credit (0)", f"{score:.1%}")


def build_app():
    import gradio as gr
    with gr.Blocks(title="German credit | AN6001") as demo:
        gr.Markdown(
            "# German credit classification\n"
            "Explore a two-input classifier trained on historical German credit records. "
            "Try age **35** and amount **3,000**, then change one value at a time.\n\n"
            "Use fictional inputs only. This classroom example is unsuitable for lending decisions."
        )
        with gr.Row():
            age = gr.Number(label="Age in years (19–75)", value=35, precision=0)
            amount = gr.Number(label="Credit amount in dataset units (250–18,424)", value=3000)
        run = gr.Button("Predict credit label", variant="primary")
        with gr.Row():
            label = gr.Textbox(label="Predicted label", interactive=False)
            score = gr.Textbox(label="Estimated probability of class 1", interactive=False)
        run.click(fn=predict, inputs=[age, amount], outputs=[label, score])
        gr.Markdown(
            "**Reading the score**  ·  The percentage always refers to class 1, even if "
            "the predicted label is 0. The model was selected from three candidates "
            "by validation ROC-AUC using age and credit amount only."
        )
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
    )
