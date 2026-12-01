
import pandas as pd
import joblib
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


def recommend(
    day_type="Weekday",
    weather="Clear",
    start_hour=6,
    end_hour=22
):

    if day_type not in ["Weekday", "Weekend"]:
        raise ValueError("Invalid day type.")

    if not 0 <= start_hour <= end_hour <= 23:
        raise ValueError("Invalid hour range.")

    df = pd.read_csv(
        BASE_DIR / "traffic_ml_dataset.csv",
        keep_default_na=False
    )

    model = joblib.load(
        BASE_DIR / "models/random_forest_regressor.joblib"
    )

    metadata = joblib.load(
        BASE_DIR / "models/model_metadata.joblib"
    )

    feature_columns = metadata["features"]

    df["date_time"] = pd.to_datetime(
        df["date_time"]
    )

    # Use historical training observations only

    df = df[
        df["date_time"] <
        metadata["validation_start"]
    ].copy()

    weekend = 1 if day_type == "Weekend" else 0

    subset = df[
        (df["is_weekend"] == weekend) &
        (df["weather_main"] == weather) &
        (df["hour"].between(start_hour, end_hour))
    ].copy()

    logger.info(
        "Recommendation requested: %s, %s, hours %s-%s",
        day_type, weather, start_hour, end_hour
    )

    if subset.empty:

        logger.warning("No matching historical observations.")

        return pd.DataFrame(), "No matching records."

    subset["predicted_traffic"] = model.predict(
        subset[feature_columns]
    )

    summary = subset.groupby("hour").agg(

        Historical_Average=(
            "traffic_volume", "mean"
        ),

        Predicted_Average=(
            "predicted_traffic", "mean"
        ),

        Observations=(
            "traffic_volume", "size"
        )
    )

    # Require sufficient historical observations

    summary = summary[
        summary["Observations"] >= 10
    ]

    summary = summary.sort_values(
        "Predicted_Average"
    ).head(3)

    if summary.empty:

        logger.warning("Insufficient matching observations.")

        return summary, "Insufficient historical evidence."

    best_hour = int(summary.index[0])

    predicted = summary.iloc[0]["Predicted_Average"]

    message = (
        f"For a {day_type.lower()} journey during "
        f"{weather.lower()} weather, consider travelling "
        f"between {best_hour:02d}:00 and "
        f"{(best_hour + 1) % 24:02d}:00. "
        f"The estimated average traffic volume is "
        f"{predicted:.0f} vehicles. "
        f"This recommendation is based on historical "
        f"conditions rather than real-time traffic."
    )

    logger.info("Travel recommendation generated.")

    return summary.round(2), message


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                BASE_DIR / "recommendation.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )

    results, message = recommend()

    print(results.to_string())
    print(message)
