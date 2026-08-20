import os
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB upload cap

# Must match the input size the model was trained on.
IMAGE_SIZE = 256

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")

CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

# Load the model once at startup rather than per-request.
# compile=False: we only need this model for inference (model.predict),
# never for training/fine-tuning, so we skip reconstructing the old
# optimizer/loss config. This avoids a Keras version-compatibility error
# where old .h5 files store loss `reduction="auto"`, which newer Keras
# versions no longer accept.
MODEL_PATH = BASE_DIR / "model.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
except Exception as exc:  # noqa: BLE001 - want to surface any load failure clearly
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {exc}") from exc


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict(img: Image.Image) -> tuple[str, float]:
    """Run the model on a PIL image and return (predicted_class, confidence)."""
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = round(100 * float(np.max(predictions[0])), 2)
    return predicted_class, confidence


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method != "POST":
        return render_template("index.html")

    if "file" not in request.files:
        return render_template("index.html", message="No file selected.")

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", message="No file selected.")

    if not allowed_file(file.filename):
        return render_template(
            "index.html", message="Unsupported file type. Please upload a JPG or PNG image."
        )

    # Unique filename so concurrent uploads never collide or overwrite each other.
    original_name = secure_filename(file.filename)
    ext = original_name.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = UPLOAD_FOLDER / unique_name
    file.save(filepath)

    # Verify the upload is actually a valid image before feeding it to the model.
    try:
        img = Image.open(filepath).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    except UnidentifiedImageError:
        filepath.unlink(missing_ok=True)
        return render_template(
            "index.html", message="That file isn't a valid image. Please try another."
        )

    try:
        predicted_class, confidence = predict(img)
    except Exception:  # noqa: BLE001 - don't leak internals to the user
        filepath.unlink(missing_ok=True)
        return render_template(
            "index.html", message="Something went wrong while analyzing the image. Please try again."
        )

    image_url = url_for("static", filename=f"uploads/{unique_name}")
    return render_template(
        "index.html",
        image_path=image_url,
        predicted_label=predicted_class,
        confidence=confidence,
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)