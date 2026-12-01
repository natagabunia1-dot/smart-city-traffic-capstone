
import pandas as pd
import matplotlib.pyplot as plt
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "traffic_features.csv"
OUTPUT_DIR = BASE_DIR / "figures"


def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300)

    logger.info("Figure saved to %s", path)

    plt.show()
    plt.close(fig)


def create_visualisations(df):

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Figure 1: Average hourly traffic

    hourly = df.groupby("hour")[
        "traffic_volume"
    ].mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        hourly.index,
        hourly.values,
        color="steelblue"
    )

    ax.set_title("Average Traffic Volume by Hour")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_xticks(range(24))
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "01_hourly_traffic.png")

    # Figure 2: Weekday versus weekend

    weekday = df[df["is_weekend"] == 0].groupby(
        "hour"
    )["traffic_volume"].mean()

    weekend = df[df["is_weekend"] == 1].groupby(
        "hour"
    )["traffic_volume"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        weekday.index,
        weekday.values,
        label="Weekday",
        marker="o"
    )

    ax.plot(
        weekend.index,
        weekend.values,
        label="Weekend",
        marker="o"
    )

    ax.set_title("Weekday and Weekend Traffic Patterns")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_xticks(range(24))
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "02_weekday_weekend.png")

    # Figure 3: Congestion probability by hour

    congestion = df.groupby("hour")[
        "congestion"
    ].mean() * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        congestion.index,
        congestion.values,
        color="darkorange"
    )

    ax.set_title("Congestion Probability by Hour")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Congestion Probability (%)")
    ax.set_xticks(range(24))
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "03_hourly_congestion.png")


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(
                BASE_DIR / "visualisations.log",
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

        logger.info(
            "Loaded %s observations for visualisation",
            len(df)
        )

        create_visualisations(df)

        logger.info("All visualisations completed.")

        return 0

    except Exception:

        logger.error(
            "Visualisation failed.",
            exc_info=True
        )

        return 1


if __name__ == "__main__":

    exit_code = main()

    if exit_code != 0:
        raise SystemExit(exit_code)
