import pandas as pd
import numpy as np

df = pd.read_csv("train_2009_2010_weather.csv")
# print(df.shape)
# print(df.dtypes)
# print(df.isna().mean().sort_values(ascending=False).head(10))

df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], utc=True)
df["pickup_dt_local"] = df["pickup_datetime"].dt.tz_convert("America/New_York")

df["hour"] = df["pickup_dt_local"].dt.floor(
    "h",
    ambiguous="NaT",
    nonexistent="NaT"
)

print("NaN у hour:", df["hour"].isna().sum())
print("dtype hour:", df["hour"].dtype)
print(df[["pickup_datetime", "pickup_dt_local", "hour"]].head(3))

df["hour"] = df["pickup_dt_local"].dt.floor("h", ambiguous="NaT", nonexistent="NaT")
df = df.dropna(subset=["hour"]).copy()

print("NaN у hour після drop:", df["hour"].isna().sum())

before = len(df)

# базові фільтри
df = df[df["passenger_count"].between(1, 6)]
df = df[df["fare_amount"] > 0]

# опційно (але бажано): координати в межах NYC
df = df[
    df["pickup_longitude"].between(-74.3, -73.7) &
    df["pickup_latitude"].between(40.5, 41.0) &
    df["dropoff_longitude"].between(-74.3, -73.7) &
    df["dropoff_latitude"].between(40.5, 41.0)
]

after = len(df)
print("Видалено рядків:", before - after, "(", round((before-after)/before*100, 4), "% )")

df = df.drop(columns=["snow", "wpgt", "coco", "pickup_hour"], errors="ignore")

weather_cols = ["temp", "rhum", "prcp", "wspd", "pres"]
for c in weather_cols:
    df[c] = df[c].fillna(df[c].median())

print(df[weather_cols].isna().sum())

hourly = df.groupby("hour").agg(
    rides_count=("key", "count"),
    temp=("temp", "mean"),
    rhum=("rhum", "mean"),
    prcp=("prcp", "mean"),
    wspd=("wspd", "mean"),
    pres=("pres", "mean"),
).reset_index()

print(hourly.shape)
print(hourly.head())
print(hourly["rides_count"].describe())

hourly = hourly.sort_values("hour").reset_index(drop=True)

hourly["hour_of_day"] = hourly["hour"].dt.hour
hourly["day_of_week"] = hourly["hour"].dt.dayofweek
hourly["month"] = hourly["hour"].dt.month

hourly["hour_sin"] = np.sin(2*np.pi*hourly["hour_of_day"]/24)
hourly["hour_cos"] = np.cos(2*np.pi*hourly["hour_of_day"]/24)

hourly["lag_1"] = hourly["rides_count"].shift(1)
hourly["lag_24"] = hourly["rides_count"].shift(24)
hourly["roll_24_mean"] = hourly["rides_count"].rolling(24).mean()

hourly = hourly.dropna().reset_index(drop=True)

# print(hourly.shape)
# print(hourly.isna().sum().sort_values(ascending=False).head())
# print(hourly.head())

hourly.to_csv("hourly_demand_features.csv", index=False)









