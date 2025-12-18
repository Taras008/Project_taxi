import pandas as pd
from datetime import datetime
from meteostat import Point, Hourly


def load_taxi_data(path: str) -> pd.DataFrame:
    """Load the filtered taxi dataset (1 million rows, 2009–2010)."""
    print("Loading taxi subset...")
    df = pd.read_csv(path, parse_dates=["pickup_datetime"])

    # pickup_datetime у UTC → робимо timezone-aware
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], utc=True)

    print(f"Loaded rows: {len(df):,}")
    return df


def load_weather_data(start: datetime, end: datetime) -> pd.DataFrame:
    """Download hourly weather data for NYC from Meteostat."""
    print("Downloading weather data from Meteostat...")

    nyc = Point(40.7128, -74.0060)  # координати центру Нью-Йорка

    # Отримуємо погодні дані по годинах, timezone=UTC (важливо!)
    weather = Hourly(nyc, start, end, timezone="UTC").fetch()

    # Перетворюємо індекс у колонку time
    weather = weather.reset_index()

    print(f"Weather rows downloaded: {len(weather):,}")
    return weather


def merge_taxi_weather(taxi: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Merge taxi and weather data on hourly timestamp."""

    print("Merging taxi + weather...")

    # Округляємо до години (UTC) та робимо naive datetime (без timezone)
    taxi["pickup_hour"] = (
        taxi["pickup_datetime"]
        .dt.floor("h")
        .dt.tz_localize(None)
    )

    weather["pickup_hour"] = (
        weather["time"]
        .dt.floor("h")
        .dt.tz_convert(None)
    )

    # Обираємо фічі, які будемо мерджити
    weather_cols = [
        "pickup_hour",
        "temp",   # температура, °C
        "rhum",   # відносна вологість
        "prcp",   # опади мм
        "snow",   # сніг мм
        "wspd",   # швидкість вітру
        "wpgt",   # пориви вітру
        "pres",   # тиск
        "coco",   # погодні умови (індекс)
    ]

    weather_small = weather[weather_cols]

    merged = taxi.merge(weather_small, on="pickup_hour", how="left")

    print(f"Merged rows: {len(merged):,}")
    return merged


def main():
    taxi_path = "train_2009_2010.csv"
    taxi = load_taxi_data(taxi_path)

    # Визначаємо час роботи датасету
    start = taxi["pickup_datetime"].min().tz_convert(None).to_pydatetime()
    end = taxi["pickup_datetime"].max().tz_convert(None).to_pydatetime()
    print(f"Weather data range: {start} → {end}")

    # Завантажуємо погоду
    weather = load_weather_data(start, end)

    # Мерджимо
    merged = merge_taxi_weather(taxi, weather)

    # Зберігаємо результат у корінь
    out_path = "train_2009_2010_weather.csv"
    merged.to_csv(out_path, index=False)
    print(f"Saved final dataset to: {out_path}")


if __name__ == "__main__":
    main()
