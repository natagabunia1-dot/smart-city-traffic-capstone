
import pandas as pd
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "traffic_features.csv"
LOG_FILE = BASE_DIR / "application.log"


def search_traffic(df, date_input):

    logger.info(
        "Command: search traffic | Date: %s",
        date_input
    )

    try:

        timestamp = pd.to_datetime(
            date_input,
            format="%Y-%m-%d %H:%M"
        )

        results = df.loc[
            df["date_time"] == timestamp,
            [
                "date_time",
                "traffic_volume",
                "weather_main",
                "temperature_c"
            ]
        ]

        if results.empty:
            print("No records found for this date and time.")
        else:
            print(results.to_string(index=False))

    except ValueError:

        logger.error(
            "Invalid date input: %s",
            date_input
        )

        print("Use the format YYYY-MM-DD HH:MM.")


def high_traffic_hours(df):

    logger.info("Command: high traffic hours")

    results = df.groupby("hour")[
        "traffic_volume"
    ].mean().sort_values(
        ascending=False
    ).head(5)

    print("\nTop five busiest hours:")
    print(results.round(2).to_string())


def compare_weekdays(df):

    logger.info("Command: compare weekday and weekend")

    results = df.groupby("is_weekend")[
        "traffic_volume"
    ].mean()

    print("\nAverage weekday traffic:",
          round(results.loc[0], 2))

    print("Average weekend traffic:",
          round(results.loc[1], 2))


def recommend_travel(df):

    logger.info("Command: recommend travel periods")

    results = df.groupby("hour")[
        "traffic_volume"
    ].mean().sort_values().head(3)

    print("\nRecommended quieter travel hours:")

    for hour, volume in results.items():

        print(
            f"{hour:02d}:00 - "
            f"{volume:.0f} vehicles on average"
        )

    print(
        "\nRecommendations are based on historical "
        "traffic patterns, not real-time forecasts."
    )


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                LOG_FILE,
                mode="a",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ],
        force=True
    )

    try:

        df = pd.read_csv(
            DATA_FILE,
            keep_default_na=False
        )

        df["date_time"] = pd.to_datetime(
            df["date_time"]
        )

        logger.info(
            "Application loaded %s records",
            len(df)
        )

        while True:

            print("\nSMART CITY TRAFFIC ANALYTICS")
            print("1. Search traffic by date and time")
            print("2. Identify high-traffic hours")
            print("3. Compare weekdays and weekends")
            print("4. Recommend quieter travel periods")
            print("0. Exit")

            choice = input(
                "Select an option: "
            ).strip()

            logger.info(
                "Menu option selected: %s",
                choice
            )

            if choice == "1":

                date_input = input(
                    "Enter date and time (YYYY-MM-DD HH:MM): "
                )

                search_traffic(df, date_input)

            elif choice == "2":

                high_traffic_hours(df)

            elif choice == "3":

                compare_weekdays(df)

            elif choice == "4":

                recommend_travel(df)

            elif choice == "0":

                logger.info("Application closed.")
                print("Thank you for using the application.")
                break

            else:

                logger.error(
                    "Invalid menu option: %s",
                    choice
                )

                print("Invalid option. Please try again.")

    except Exception:

        logger.error(
            "Application could not complete.",
            exc_info=True
        )


if __name__ == "__main__":

    main()
