"""
FruitSense AI — Flask Backend API
===================================
"""

import os
import io
import json
import base64
import logging
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from PIL import Image, ImageOps

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("FruitSense")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_DIR   = "./model_output"
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = (64, 64)

RIPENESS_META = {
    "ripe": {
        "color": "#3fb950",
        "emoji": "✅",
        "advice": "This fruit is at peak ripeness. Best consumed now or within 1–3 days.",
        "shelf_life": "1–3 days at room temperature, up to 7 days refrigerated.",
    },
    "unripe": {
        "color": "#f0883e",
        "emoji": "🟡",
        "advice": "This fruit needs more time to ripen.",
        "shelf_life": "Allow 2–7 days to ripen.",
    },
    "overripe": {
        "color": "#f85149",
        "emoji": "⚠️",
        "advice": "This fruit is overripe. Use immediately.",
        "shelf_life": "Use within 24 hours.",
    },
}

# ─────────────────────────────────────────────
# MODEL CLASS
# ─────────────────────────────────────────────
class FruitModel:
    def __init__(self):
        self.model = None
        self.class_map = {}
        self.idx_to_cls = {}
        self._loaded = False

    def load(self):
        if self._loaded:
            return

        if not os.path.exists(MODEL_PATH):
            log.warning(f"Model not found at {MODEL_PATH}")
            return

        log.info("Loading model…")
        self.model = tf.keras.models.load_model(MODEL_PATH)

        with open(LABELS_PATH) as f:
            self.class_map = json.load(f)

        self.idx_to_cls = {v: k for k, v in self.class_map.items()}
        self._loaded = True

        log.info(f"Model loaded: {list(self.class_map.keys())}")

    @property
    def is_loaded(self):
        return self._loaded

    def preprocess(self, pil_img):
        img = ImageOps.exif_transpose(pil_img).convert("RGB").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, pil_img):
        if not self._loaded:
            raise RuntimeError("Model not loaded")

        # ── Prediction ──
        arr = self.preprocess(pil_img)
        probs = self.model.predict(arr, verbose=0)[0]

        top_idx = int(np.argmax(probs))
        top_cls = self.idx_to_cls[top_idx]
        top_conf = float(probs[top_idx])

        # ── Breakdown ──
        breakdown = sorted(
            [
                {
                    "label": self.idx_to_cls[i],
                    "confidence": round(float(p) * 100, 2)
                }
                for i, p in enumerate(probs)
            ],
            key=lambda x: x["confidence"],
            reverse=True
        )

        meta = RIPENESS_META.get(top_cls, {})

        # ── Harvest Logic ──
        if top_cls == "ripe":
            harvest = "Yes ✅ (Ready to harvest now)"
        elif top_cls == "unripe":
            harvest = "No ❌ (Not ready yet)"
        else:
            harvest = "Too late ⚠️ (Past ideal stage)"

        # ── Response ──
        return {
            "ripeness": top_cls,
            "confidence": round(top_conf * 100, 2),
            "color": meta.get("color", "#888"),
            "emoji": meta.get("emoji", ""),
            "advice": meta.get("advice", ""),
            "shelf_life": meta.get("shelf_life", ""),
            "harvest": harvest,   # ✅ NEW FIELD
            "breakdown": breakdown,
            "model_version": "EfficientNetB3-v1",
        }


fruit_model = FruitModel()

# ─────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

@app.before_request
def load_model():
    fruit_model.load()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": fruit_model.is_loaded,
    })

@app.route("/predict", methods=["POST"])
def predict_api():
    if not fruit_model.is_loaded:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json()

    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        b64 = data["image"].split(",")[-1]
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes))

        result = fruit_model.predict(img)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/metrics")
def metrics():
    path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No metrics found"}), 404


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 FruitSense AI running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)