"""
app/api.py
----------
REST API server for the SMS Spam Classifier (Flask).

Endpoints:
    GET  /               → Health check
    POST /predict        → Single message classification
    POST /predict/batch  → Batch classification
    GET  /model/info     → Metadata about the loaded model

Run locally:
    python app/api.py

Or with gunicorn (production):
    gunicorn -w 4 -b 0.0.0.0:5000 "app.api:create_app()"
"""

import os
import sys
import json
import time
from datetime import datetime

# ── Make sure project root is on path ────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from flask import Flask, request, jsonify
except ImportError:
    raise ImportError("Flask is required: pip install flask")

from src.predictor import SpamPredictor


# ─────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────

def create_app():
    app = Flask(__name__)

    # Load model once at startup
    predictor = SpamPredictor()
    print("[API] Model loaded and ready.")

    # ── Routes ────────────────────────────────────────────────────────

    @app.route("/", methods=["GET"])
    def health():
        """Health check endpoint."""
        return jsonify({
            "status": "ok",
            "service": "SMS Spam Classifier API",
            "version": "1.0.0",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        })

    @app.route("/predict", methods=["POST"])
    def predict():
        """
        Classify a single SMS message.

        Request body (JSON):
            { "message": "Your text here" }

        Response:
            {
                "label":         "spam" | "ham",
                "confidence":    float,
                "probabilities": { "ham": float, "spam": float },
                "cleaned_text":  str,
                "latency_ms":    float
            }
        """
        data = request.get_json(silent=True)
        if not data or "message" not in data:
            return jsonify({"error": "Request body must contain a 'message' field."}), 400

        message = str(data["message"]).strip()
        if not message:
            return jsonify({"error": "'message' cannot be empty."}), 400

        t0 = time.perf_counter()
        result = predictor.predict(message)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return jsonify({**result, "latency_ms": latency_ms})

    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        """
        Classify a batch of SMS messages.

        Request body (JSON):
            { "messages": ["msg1", "msg2", ...] }

        Response:
            {
                "results": [ {label, confidence, ...}, ... ],
                "total":   int,
                "spam_count": int,
                "ham_count":  int,
                "latency_ms": float
            }
        """
        data = request.get_json(silent=True)
        if not data or "messages" not in data:
            return jsonify({"error": "Request body must contain a 'messages' list."}), 400

        messages = data["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            return jsonify({"error": "'messages' must be a non-empty list."}), 400
        if len(messages) > 100:
            return jsonify({"error": "Batch limited to 100 messages per request."}), 400

        t0 = time.perf_counter()
        results = predictor.predict_batch([str(m) for m in messages])
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        spam_count = sum(1 for r in results if r["label"] == "spam")
        return jsonify({
            "results":    results,
            "total":      len(results),
            "spam_count": spam_count,
            "ham_count":  len(results) - spam_count,
            "latency_ms": latency_ms,
        })

    @app.route("/model/info", methods=["GET"])
    def model_info():
        """Return metadata about the loaded model."""
        return jsonify(predictor.info())

    # ── Error handlers ────────────────────────────────────────────────

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found."}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed."}), 405

    @app.errorhandler(500)
    def internal_error(e):
        return jsonify({"error": "Internal server error."}), 500

    return app


# ─────────────────────────────────────────────
# Dev server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    print("\n[API] Starting development server at http://127.0.0.1:5000")
    print("[API] Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
