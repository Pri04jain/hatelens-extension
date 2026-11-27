"""
Flask Backend — Main Entry Point
Hate Speech Detection API for Chrome Extension

Endpoints:
  POST /analyze       — Analyze a list of text chunks
  GET  /health        — Health check
"""

from flask import Flask, request, jsonify
from flask_cors import CORS

from detector import detect_language
from normalizer import normalize_to_english
from classifier import classify
from config import MAX_COMMENTS_PER_SCAN

app = Flask(__name__)

# Allow requests from Chrome extension (any origin)
CORS(app)


# ─── Health Check ─────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running", "max_per_scan": MAX_COMMENTS_PER_SCAN})


# ─── Main Analysis Endpoint ───────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Analyze a list of text chunks extracted from a webpage.

    Request body (JSON):
    {
        "texts": ["comment 1", "comment 2", ...]
    }

    Response (JSON):
    {
        "results": [
            {
                "original": "yaar tu bahut bura hai",
                "translated": "dude you are very bad",
                "language": {"code": "hi", "name": "Hindi", "is_english": false},
                "label": "abusive",
                "confidence": 0.88,
                "reason": "Direct personal insult",
                "binary_confidence": 0.91,
                "escalated_to_fine_grained": true
            },
            ...
        ],
        "summary": {
            "total": 25,
            "hate_speech": 2,
            "abusive": 5,
            "threatening": 1,
            "sarcastic_hate": 0,
            "neutral": 17
        }
    }
    """
    data = request.get_json(silent=True)

    if not data or "texts" not in data:
        return jsonify({"error": "Request must include a 'texts' array"}), 400

    texts = data["texts"]

    if not isinstance(texts, list):
        return jsonify({"error": "'texts' must be an array"}), 400

    # Enforce max limit to protect free tier rate limits
    texts = texts[:MAX_COMMENTS_PER_SCAN]

    results = []
    summary = {
        "total": len(texts),
        "hate_speech": 0,
        "abusive": 0,
        "threatening": 0,
        "sarcastic_hate": 0,
        "neutral": 0
    }

    for text in texts:
        if not text or not isinstance(text, str) or len(text.strip()) < 3:
            continue

        text = text.strip()

        # ── Layer 1: Language Detection ──────────────────────────────────────
        language = detect_language(text)

        # ── Layer 2: Normalization (skip if already English) ─────────────────
        if language["is_english"]:
            english_text = text
            translation_info = {"translated": text, "success": True, "error": None}
        else:
            translation_info = normalize_to_english(text, language["name"])
            english_text = translation_info["translated"]

        # ── Layer 3: Classification ───────────────────────────────────────────
        classification = classify(english_text)

        # ── Build result ──────────────────────────────────────────────────────
        label = classification["label"]
        result = {
            "original": text,
            "translated": english_text if not language["is_english"] else None,
            "language": language,
            "label": label,
            "confidence": classification["confidence"],
            "reason": classification.get("reason", ""),
            "binary_confidence": classification.get("binary_confidence", 0.0),
            "escalated_to_fine_grained": classification.get("escalated_to_fine_grained", False)
        }
        results.append(result)

        # Update summary counts
        if label in summary:
            summary[label] += 1

    return jsonify({"results": results, "summary": summary})


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Hate Speech Detection Backend")
    print("  Running on http://localhost:5001")
    print("  Extension can reach it at http://localhost:5001/analyze")
    print("=" * 60)
    app.run(debug=False, port=5001)
