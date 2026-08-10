"""Flask web app for the cognitive decline staging classifier."""

from __future__ import annotations

import pandas as pd
from flask import Flask, jsonify, render_template, request

from beam.model import (
    FEATURE_INFO,
    FEATURES,
    TrainedModel,
    explain_waterfall_png,
    predict,
    predict_batch,
    train_model,
)

_trained_model: TrainedModel | None = None


def get_trained_model() -> TrainedModel:
    global _trained_model
    if _trained_model is None:
        _trained_model = train_model()
    return _trained_model


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        result = None
        errors = {}
        values = {f: "" for f in FEATURES}

        if request.method == "POST":
            inputs = {}
            for feature in FEATURES:
                raw = request.form.get(feature, "").strip()
                values[feature] = raw
                info = FEATURE_INFO[feature]
                try:
                    value = float(raw)
                except ValueError:
                    errors[feature] = "Enter a number."
                    continue
                if value < info["min"] or value > info["max"]:
                    errors[feature] = f"Must be between {info['min']} and {info['max']}."
                    continue
                inputs[feature] = value

            if not errors:
                trained = get_trained_model()
                result = predict(trained, inputs)
                result["shap_waterfall"] = explain_waterfall_png(trained, inputs, result["pred_idx"])

        return render_template(
            "index.html",
            features=FEATURES,
            feature_info=FEATURE_INFO,
            values=values,
            errors=errors,
            result=result,
        )

    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        rows = None
        error = None
        filename = None
        summary = None

        if request.method == "POST":
            file = request.files.get("csv_file")
            if not file or file.filename == "":
                error = "Choose a CSV file to upload."
            elif not file.filename.lower().endswith(".csv"):
                error = "File must be a .csv."
            else:
                filename = file.filename
                try:
                    df = pd.read_csv(file.stream)
                except Exception:
                    error = "Could not parse that file as CSV."
                else:
                    try:
                        rows = predict_batch(get_trained_model(), df)
                    except ValueError as exc:
                        error = str(exc)

            if rows is not None:
                comparable = [r for r in rows if r["match"] != "NA"]
                correct = sum(1 for r in comparable if r["match"] == "Yes")
                summary = {
                    "total": len(rows),
                    "comparable": len(comparable),
                    "correct": correct,
                    "accuracy": round(100 * correct / len(comparable), 1) if comparable else None,
                }

        return render_template(
            "batch.html",
            features=FEATURES,
            rows=rows,
            error=error,
            filename=filename,
            summary=summary,
        )

    @app.route("/batch/explain", methods=["POST"])
    def batch_explain():
        payload = request.get_json(silent=True) or {}
        raw_features = payload.get("features", {})

        inputs = {}
        for feature in FEATURES:
            value = raw_features.get(feature)
            if value is None:
                return jsonify({"error": f"Missing value for {feature}."}), 400
            try:
                inputs[feature] = float(value)
            except (TypeError, ValueError):
                return jsonify({"error": f"Invalid value for {feature}."}), 400

        trained = get_trained_model()
        result = predict(trained, inputs)
        image = explain_waterfall_png(trained, inputs, result["pred_idx"])

        return jsonify({"prediction": result["prediction"], "image": image})

    return app


app = create_app()


def main() -> None:
    app.run(debug=True)


if __name__ == "__main__":
    main()
