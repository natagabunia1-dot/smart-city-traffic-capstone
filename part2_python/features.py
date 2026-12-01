
import pandas as pd
import numpy as np
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "traffic_cleaned.csv"
OUTPUT_FILE = BASE_DIR / "traffic_features.csv"
LOG_FILE = BASE_DIR / "features.log"


def engineer_features(df):

    df = df.copy()

    logger.info(
        "Before feature engineering: %s rows, %s columns",
        df.shape[0], df.shape[1]
    )

    # Time-related features

    df["date_time"] = pd.to_datetime(df["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["month"] = df["date_time"].dt.month
    df["year"] = df["date_time"].dt.year

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["is_holiday"] = (
        df["holiday"] != "None"
    ).astype(int)

    # Cyclical time encoding

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    logger.info("Time features created.")

    # Derived weather features

    df["temperature_c"] = df["temp"] - 273.15

    df["is_raining"] = (
        df["rain_1h"] > 0
    ).astype(int)

    df["is_snowing"] = (
        df["snow_1h"] > 0
    ).astype(int)

    df["is_clear"] = (
        df["weather_main"] == "Clear"
    ).astype(int)

    df["is_rush_hour"] = (
        df["hour"].between(7, 9) |
        df["hour"].between(16, 18)
    ).astype(int)

    logger.info("Weather and rush-hour features created.")

    # Encode categorical weather conditions

    weather_encoded = pd.get_dummies(
        df["weather_main"],
        prefix="weather",
        dtype=int
    )

    df = pd.concat(
        [df, weather_encoded],
        axis=1
    )

    logger.info(
        "Created %s weather indicator columns.",
        weather_encoded.shape[1]
    )

    # Numerical normalisation

    for col in ["temp", "clouds_all"]:

        minimum = df[col].min()
        maximum = df[col].max()

        logger.debug(
            "%s minimum=%s maximum=%s",
            col, minimum, maximum
        )

        if maximum > minimum:

            df[col + "_scaled"] = (
                (df[col] - minimum) /
                (maximum - minimum)
            )

        else:
            df[col + "_scaled"] = 0.0

    logger.info("Numerical scaling completed.")

    # Data-driven congestion categories

    lower_threshold = df["traffic_volume"].quantile(0.25)
    upper_threshold = df["traffic_volume"].quantile(0.75)

    logger.debug(
        "Traffic quartiles: Q1=%s Q3=%s",
        lower_threshold, upper_threshold
    )

    conditions = [
        df["traffic_volume"] <= lower_threshold,
        df["traffic_volume"] <= upper_threshold
    ]

    categories = ["Low", "Medium"]

    df["congestion_category"] = np.select(
        conditions,
        categories,
        default="High"
    )

    # Binary congestion target from Part 1

    df["congestion"] = (
        df["traffic_volume"] > 5500
    ).astype(int)

    logger.info("Congestion target variables created.")

    logger.info(
        "After feature engineering: %s rows, %s columns",
        df.shape[0], df.shape[1]
    )

    return df


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                LOG_FILE,
                mode="w",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ],
        force=True
    )

    try:

        df = pd.read_csv(
            INPUT_FILE,
            keep_default_na=False
        )

        df = engineer_features(df)

        df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        logger.info(
            "Feature dataset saved to %s",
            OUTPUT_FILE
        )

        return 0

    except Exception:

        logger.error(
            "Feature engineering failed.",
            exc_info=True
        )

        return 1


if __name__ == "__main__":

    exit_code = main()

    if exit_code != 0:
        raise SystemExit(exit_code)
