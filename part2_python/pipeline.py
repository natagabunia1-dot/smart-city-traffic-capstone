
import pandas as pd
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR.parent / "data" / "traffic.csv"
OUTPUT_FILE = BASE_DIR / "traffic_cleaned.csv"
LOG_FILE = BASE_DIR / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume"
]


def configure_logging(level=logging.INFO):

    logging.basicConfig(
        level=level,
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


def load_data(file_path):

    df = pd.read_csv(
        file_path,
        keep_default_na=False,
        na_values=[""]
    )

    logger.info(
        "Loaded raw dataset: %s rows and %s columns",
        df.shape[0],
        df.shape[1]
    )

    return df


def validate_schema(df):

    missing = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    logger.info("Schema validation successful.")

    return df


def clean_data(df):

    df = df.copy()

    # Standardise categorical values

    categorical_columns = [
        "holiday",
        "weather_main",
        "weather_description"
    ]

    for col in categorical_columns:

        original = df[col].copy()

        cleaned = df[col].astype("string").str.strip()

        if col == "weather_main":
            cleaned = cleaned.str.title()

        elif col == "weather_description":
            cleaned = cleaned.str.lower()

        df[col] = cleaned.fillna(
            "None" if col == "holiday" else "Unknown"
        )

        changed = (
            original.fillna("__MISSING__") != df[col]
        ).sum()

        if changed:
            logger.warning(
                "%s: standardised or filled %s rows",
                col, changed
            )
        else:
            logger.info(
                "%s: no categorical corrections needed",
                col
            )

    # Parse date and time

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    invalid_dates = df["date_time"].isna().sum()

    if invalid_dates > 0:

        df = df.dropna(subset=["date_time"])

        logger.warning(
            "Dropped %s rows with invalid timestamps",
            invalid_dates
        )

    else:
        logger.info("All timestamps are valid.")

    # Validate numerical columns

    numeric_columns = [
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "traffic_volume"
    ]

    for col in numeric_columns:

        original_missing = df[col].isna().sum()

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        new_missing = (
            df[col].isna().sum() - original_missing
        )

        if new_missing > 0:
            logger.warning(
                "%s: %s non-numeric values found",
                col, new_missing
            )
        else:
            logger.info(
                "%s: numeric validation successful",
                col
            )

    # Remove exact duplicate rows

    duplicates = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    if duplicates > 0:
        logger.warning(
            "Removed %s exact duplicate rows",
            duplicates
        )
    else:
        logger.info("No exact duplicate rows found.")

    # Identify impossible sensor readings

    invalid_rules = {
        "temp": (
            (df["temp"] < 223.15) |
            (df["temp"] > 333.15)
        ),
        "rain_1h": (
            (df["rain_1h"] < 0) |
            (df["rain_1h"] > 9000)
        ),
        "snow_1h": df["snow_1h"] < 0,
        "clouds_all": (
            (df["clouds_all"] < 0) |
            (df["clouds_all"] > 100)
        )
    }

    for col, mask in invalid_rules.items():

        count = mask.sum()

        if count > 0:

            df.loc[mask, col] = np.nan

            logger.warning(
                "%s: replaced %s impossible readings with NaN",
                col, count
            )

        else:
            logger.info(
                "%s: no impossible readings detected",
                col
            )

    # Remove missing or negative traffic targets

    invalid_traffic = (
        df["traffic_volume"].isna() |
        (df["traffic_volume"] < 0)
    )

    if invalid_traffic.any():

        logger.warning(
            "Dropped %s rows with invalid traffic volume",
            invalid_traffic.sum()
        )

        df = df.loc[~invalid_traffic].copy()

    else:
        logger.info("Traffic volume validation successful.")

    # Impute weather values by calendar month

    months = df["date_time"].dt.month

    for col in [
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all"
    ]:

        missing_count = df[col].isna().sum()

        for month in range(1, 13):

            month_mask = months == month

            missing_mask = (
                month_mask & df[col].isna()
            )

            if missing_mask.any():

                median = df.loc[
                    month_mask, col
                ].median()

                if pd.isna(median):
                    median = df[col].median()

                df.loc[missing_mask, col] = median

                logger.warning(
                    "%s: imputed %s rows in month %s",
                    col,
                    missing_mask.sum(),
                    month
                )

                logger.debug(
                    "Monthly median: %s",
                    median
                )

        if missing_count == 0:
            logger.info(
                "%s: no imputation required",
                col
            )

    if df.isna().any().any():
        raise ValueError(
            "Missing values remain after cleaning."
        )

    df = df.sort_values(
        "date_time"
    ).reset_index(drop=True)

    logger.info(
        "Cleaned dataset: %s rows and %s columns",
        df.shape[0],
        df.shape[1]
    )

    return df


def main():

    configure_logging()

    try:

        df = load_data(RAW_FILE)

        df = validate_schema(df)

        df = clean_data(df)

        df.to_csv(OUTPUT_FILE, index=False)

        logger.info(
            "Cleaned dataset saved to %s",
            OUTPUT_FILE
        )

        return 0

    except Exception:

        logger.error(
            "Pipeline could not complete.",
            exc_info=True
        )

        return 1


if __name__ == "__main__":

    exit_code = main()

    if exit_code != 0:
        raise SystemExit(exit_code)
