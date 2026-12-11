import io
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "potato_model.keras"
REACTION_DIR = BASE_DIR / "money_reaction"

# Exact class order matching the trained EfficientNetB0 model
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

DISEASE_INFO = {
    "Early Blight": {
        "short_about": (
            "Early Blight causes dark brown spots with concentric rings on older "
            "leaves. It can reduce yield if severe."
        ),
        "short_action": (
            "Remove infected leaves, avoid overhead watering and apply "
            "recommended fungicides."
        ),
        "symptoms": [
            "Dark brown to black circular lesions with target-like concentric rings.",
            "Yellowing (chlorosis) around the spots, starting on lower, older foliage.",
            "Premature leaf drop under warm, humid conditions."
        ],
        "treatment": [
            "Prune and destroy heavily infected lower leaves.",
            "Water at the soil base instead of overhead to keep foliage dry.",
            "Apply protectant fungicides (such as chlorothalonil or mancozeb) per local agronomy guidelines.",
            "Rotate crops with non-solanaceous plants for 2 to 3 seasons."
        ]
    },
    "Late Blight": {
        "short_about": (
            "Late Blight produces water-soaked lesions and white fungal growth "
            "on leaves, spreading rapidly in cool, wet weather."
        ),
        "short_action": (
            "Isolate affected plants immediately, remove infected foliage and "
            "apply systemic fungicides."
        ),
        "symptoms": [
            "Irregular, pale-green to dark water-soaked patches on leaf tips and margins.",
            "White, fuzzy mold growth on the underside of leaves in high humidity.",
            "Rapid browning, wilting, and collapse of stems and tubers."
        ],
        "treatment": [
            "Remove and bag infected plant material immediately; do not compost.",
            "Improve airflow between rows and avoid evening irrigation.",
            "Apply targeted oomycete fungicides promptly when cool, wet weather is forecast.",
            "Use certified disease-free seed tubers for the next planting."
        ]
    },
    "Healthy": {
        "short_about": (
            "No spots or lesions detected. Healthy leaves are green, firm, and "
            "uniform across the leaf surface."
        ),
        "short_action": (
            "Maintain balanced irrigation, regular field scouting and preventive "
            "nutrient management."
        ),
        "symptoms": [
            "Uniform deep-green coloration without spots, rings, or mold.",
            "Firm leaf structure with intact margins and healthy veins.",
            "No signs of wilting, yellowing, or water-soaked tissue."
        ],
        "treatment": [
            "Continue routine weekly inspections, especially after rain.",
            "Maintain proper plant spacing for good air circulation.",
            "Follow balanced fertilization and consistent soil moisture practices."
        ]
    }
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES

model = None
model_load_error = None


def load_potato_model():
    global model, model_load_error
    if not MODEL_PATH.exists():
        model_load_error = f"Model file not found at: {MODEL_PATH}"
        return
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        model_load_error = None
    except Exception as exc:
        model_load_error = f"Failed to load model: {exc}"


def get_reaction_gifs():
    """Return all .gif filenames in money_reaction/ without modifying them."""
    if not REACTION_DIR.exists():
        return []
    return sorted(
        [f.name for f in REACTION_DIR.iterdir() if f.is_file() and f.suffix.lower() == ".gif"]
    )


def get_loading_gif():
    """Find a loading/thinking GIF in money_reaction/ if one exists."""
    gifs = get_reaction_gifs()
    loading_keywords = ["load", "wait", "think", "spin", "process", "analyz", "scan"]
    for gif in gifs:
        lower_name = gif.lower()
        if any(kw in lower_name for kw in loading_keywords):
            return f"/money_reaction/{gif}"
    return None


def select_reaction_gif(predicted_class):
    """Pick an existing GIF from money_reaction/ based on class name."""
    gifs = get_reaction_gifs()
    if not gifs:
        return None

    # Exclude dedicated loading GIFs from result selection when other GIFs exist
    loading_keywords = ["load", "wait", "think", "spin", "process", "analyz", "scan"]
    result_gifs = [
        g for g in gifs if not any(kw in g.lower() for kw in loading_keywords)
    ] or gifs

    key_map = {
        "Early Blight": ["early", "blight", "warn", "sad", "shock", "mild"],
        "Late Blight": ["late", "danger", "panic", "cry", "bad", "severe"],
        "Healthy": ["healthy", "happy", "good", "win", "celebrate", "money", "rich"]
    }
    keywords = key_map.get(predicted_class, [])

    for gif in result_gifs:
        lower_name = gif.lower()
        if any(kw in lower_name for kw in keywords):
            return f"/money_reaction/{gif}"

    idx = CLASS_NAMES.index(predicted_class) % len(result_gifs)
    return f"/money_reaction/{result_gifs[idx]}"


def preprocess_image(image_bytes):
    """
    EfficientNetB0 includes built-in preprocessing.
    Resize to 224x224 RGB, float32, pixel range 0-255. Do NOT divide by 255.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


load_potato_model()


@app.route("/")
def index():
    return render_template(
        "index.html",
        disease_info=DISEASE_INFO,
        loading_gif=get_loading_gif()
    )


@app.route("/money_reaction/<path:filename>")
def serve_reaction_gif(filename):
    return send_from_directory(REACTION_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": model_load_error or "Model is not loaded on the server."
        }), 500

    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Please select an image file before predicting."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": "Unsupported file format. Please upload a JPG, JPEG, or PNG image."
        }), 400

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "The uploaded file is empty."}), 400

    try:
        input_tensor = preprocess_image(image_bytes)
    except UnidentifiedImageError:
        return jsonify({
            "error": "Invalid image file. Please upload a valid potato leaf photo."
        }), 400
    except Exception as exc:
        return jsonify({"error": f"Image processing failed: {exc}"}), 400

    try:
        raw_preds = model.predict(input_tensor, verbose=0)[0]
        if np.min(raw_preds) < 0 or not np.isclose(np.sum(raw_preds), 1.0, atol=1e-2):
            probs = tf.nn.softmax(raw_preds).numpy()
        else:
            probs = np.asarray(raw_preds, dtype=np.float32)

        pred_idx = int(np.argmax(probs))
        predicted_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx] * 100.0)

        scores = [
            {
                "class_name": CLASS_NAMES[i],
                "score": round(float(probs[i] * 100.0), 2)
            }
            for i in range(len(CLASS_NAMES))
        ]

        info = DISEASE_INFO[predicted_class]
        return jsonify({
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "scores": scores,
            "short_about": info["short_about"],
            "short_action": info["short_action"],
            "symptoms": info["symptoms"],
            "treatment": info["treatment"],
            "reaction_gif": select_reaction_gif(predicted_class)
        })
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.errorhandler(413)
def file_too_large(_e):
    return jsonify({"error": "File is too large. Maximum allowed size is 10MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)
