
from flask import Flask, request, jsonify

import pandas as pd
import numpy as np
import joblib
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

model = joblib.load(
    BASE_DIR / "models/random_forest_regressor.joblib"
)

metadata = joblib.load(
    BASE_DIR / "models/model_metadata.joblib"
)

feature_columns = metadata["features"]


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "service": "Smart City Traffic Prediction",
        "model": "Random Forest Regressor",
        "version": "regression_v2",
        "status": "Active"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not isinstance(data, dict):
            raise ValueError("A JSON object is required.")

        missing = [
            col for col in feature_columns
            if col not in data
        ]

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        features = pd.DataFrame(
            [data]
        )[feature_columns]

        features = features.apply(
            pd.to_numeric,
            errors="raise"
        )

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError("Invalid numerical values.")

        prediction = float(
            model.predict(features)[0]
        )

        prediction = max(0, prediction)

        logger.info("Traffic prediction generated.")

        return jsonify({
            "predicted_traffic": round(prediction, 2),
            "model_version": "regression_v2",
            "status": "Success"
        })

    except (ValueError, TypeError, KeyError) as error:

        logger.warning("Invalid API input: %s", error)

        return jsonify({
            "error": str(error),
            "status": "Failed"
        }), 400

    except Exception:

        logger.error(
            "Prediction failed.",
            exc_info=True
        )

        return jsonify({
            "error": "Internal prediction error"
        }), 500


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                BASE_DIR / "deployment.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )

    logger.info("Starting local prediction API.")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
