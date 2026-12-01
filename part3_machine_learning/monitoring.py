
import pandas as pd
import numpy as np
import joblib
import logging

from pathlib import Path
from sklearn.metrics import mean_absolute_error

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


def monitor_model():

    df = pd.read_csv(
        BASE_DIR / "traffic_ml_dataset.csv",
        keep_default_na=False
    )

    df["date_time"] = pd.to_datetime(
        df["date_time"]
    )

    model = joblib.load(
        BASE_DIR / "models/random_forest_regressor.joblib"
    )

    metadata = joblib.load(
        BASE_DIR / "models/model_metadata.joblib"
    )

    features = metadata["features"]

    validation = df[
        (df["date_time"] >= metadata["validation_start"]) &
        (df["date_time"] < metadata["test_start"])
    ].copy()

    baseline_mae = mean_absolute_error(
        validation["traffic_volume"],
        model.predict(validation[features])
    )

    threshold = baseline_mae * 1.5

    logger.info(
        "Baseline MAE: %.2f",
        baseline_mae
    )

    logger.info(
        "Monitoring threshold: %.2f",
        threshold
    )

    test = df[
        df["date_time"] >= metadata["test_start"]
    ].copy()

    test["prediction"] = model.predict(
        test[features]
    )

    test["month"] = (
        test["date_time"].dt.to_period("M")
    )

    results = []

    for month, group in test.groupby("month"):

        mae = mean_absolute_error(
            group["traffic_volume"],
            group["prediction"]
        )

        if len(group) < 100:
            status = "INSUFFICIENT DATA"
        elif mae > threshold:
            status = "ALERT"
        else:
            status = "PASS"

        if status == "ALERT":

            logger.warning(
                "Performance alert for %s: MAE %.2f",
                month, mae
            )

        else:

            logger.info(
                "%s: MAE %.2f, Status %s",
                month, mae, status
            )

        results.append({
            "Month": str(month),
            "Records": len(group),
            "MAE": mae,
            "Baseline_MAE": baseline_mae,
            "Alert_Threshold": threshold,
            "Status": status
        })

    results = pd.DataFrame(results)

    results.to_csv(
        BASE_DIR / "monitoring_results.csv",
        index=False
    )

    logger.info("Monitoring results saved.")

    return results


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                BASE_DIR / "monitoring.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )

    monitor_model()
