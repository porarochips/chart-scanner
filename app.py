import json
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

app = Flask(__name__)
client = genai.Client()
CATALOG_PATH = Path(__file__).with_name("patterns.json")


class RunnerUpMatch(BaseModel):
    name: str = Field(description="Exact pattern name from the catalog.")
    confidence: str = Field(description="low, medium, or high.")
    note: str = Field(description="Brief reason why it is a secondary match.")


class ScanOutput(BaseModel):
    primary_pattern: str = Field(
        description="Best matching pattern from the catalog, or 'No Clear Pattern'."
    )
    confidence: str = Field(description="low, medium, or high.")
    runner_ups: list[RunnerUpMatch] = Field(
        description="Up to 2 secondary matches from the catalog, or empty list."
    )
    structure_notes: str = Field(
        description="Concise summary of visible trend, swings, and candles."
    )
    invalidation_level: str = Field(
        description="Price or swing level where the setup is invalidated."
    )


def load_catalog() -> list[dict]:
    if not CATALOG_PATH.exists():
        return []
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def crop_and_inspect(image_bytes: bytes) -> tuple[Image.Image, dict]:
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid screenshot image.")

    h, w, _ = bgr.shape

    # Trim common mobile UI edges (top bar, bottom bar, right price scale)
    y1, y2 = int(h * 0.12), int(h * 0.85)
    x1, x2 = int(w * 0.02), int(w * 0.88)
    cropped_bgr = bgr[y1:y2, x1:x2]

    hsv = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([90, 255, 255]))
    red_mask_1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([12, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([165, 50, 50]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    candle_mask = cv2.bitwise_or(green_mask, red_mask)
    ch, cw = candle_mask.shape

    left_ys = np.where(candle_mask[:, : cw // 3] > 0)[0]
    right_ys = np.where(candle_mask[:, (2 * cw) // 3 :] > 0)[0]

    trend_hint = "sideways_or_unclear"
    if len(left_ys) > 25 and len(right_ys) > 25:
        # Smaller Y coordinate = higher position on the screen
        shift = float(np.mean(left_ys) - np.mean(right_ys))
        if shift > ch * 0.06:
            trend_hint = "upward_shift"
        elif shift < -ch * 0.06:
            trend_hint = "downward_shift"

    pil_image = Image.fromarray(cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB))
    metrics = {
        "trend_hint": trend_hint,
        "bull_pixels": int(np.count_nonzero(green_mask)),
        "bear_pixels": int(np.count_nonzero(red_mask)),
    }
    return pil_image, metrics


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/scan", methods=["POST"])
def scan():
    if not os.environ.get("GEMINI_API_KEY"):
        return jsonify({"error": "GEMINI_API_KEY environment variable is missing."}), 500

    file = request.files.get("screenshot")
    if not file:
        return jsonify({"error": "No screenshot uploaded."}), 400

    symbol = request.form.get("symbol", "").strip() or "Unlabeled Chart"
    catalog = load_catalog()
    if not catalog:
        return jsonify({"error": "patterns.json is empty or missing."}), 400

    catalog_text = "\n".join(
        f"- {item.get('name', 'Unnamed')}: {item.get('rule', '')}".strip()
        for item in catalog
    )

    try:
        pil_image, cv_metrics = crop_and_inspect(file.read())

        prompt = (
            f"Symbol/Timeframe: {symbol}\n"
            f"OpenCV hints: {cv_metrics}\n"
            f"Pattern Catalog ({len(catalog)} patterns):\n{catalog_text}\n\n"
            "Match the chart against the catalog. Choose 'No Clear Pattern' if no "
            "pattern in the catalog clearly fits. State a concrete invalidation level."
        )

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=[pil_image, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ScanOutput,
                temperature=0.2,
            ),
        )

        parsed = ScanOutput.model_validate_json(response.text)
        return jsonify({
            "symbol": symbol,
            "pattern_count": len(catalog),
            "cv_metrics": cv_metrics,
            "result": parsed.model_dump(),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)