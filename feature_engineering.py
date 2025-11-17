import numpy as np
import pandas as pd

# load cleaned data with anomalies
df = pd.read_csv("updatedDataset/cleaned_with_anomalies.csv", parse_dates=["Datetime"])

# temporal features
df["hour"] = df["Datetime"].dt.hour
df["weekday"] = df["Datetime"].dt.weekday
df["month"] = df["Datetime"].dt.month

# represent hour as unit circle coordinates to show that pollution levels are cyclic
# so that hour 23 and hour 0 are closely related
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)

# is data in a peak hour period (0700-1000 or 1600-2000)
df["is_peak"] = ((df["is_morning_peak"] == 1) | (df["is_evening_peak"] == 1)).astype(int)

pollutant_cols = ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]
# lagged hours concentrations
lags = [1, 3, 6, 12]
for col in pollutant_cols:
    if col not in df.columns:
        print(f"Pollutant {col} does not exist")
        continue
    # insert data from `lag` hours ago
    # note that this will create NaNs for the first `lag` rows since there is no data before that
    # these NaN rows will be dropped later
    for lag in lags:
        df[f"{col}_lag_{lag}hr"] = df[col].shift(lag)

# dependency hours from short term to long term
moving_hrs = [3, 6, 12]
for col in pollutant_cols:
    if col not in df.columns:
        print(f"Pollutant {col} does not exist")
        continue
    # calculate moving average of the past `h` hours
    # simliar to lag, this will create NaNs for the first `h-1` rows since there is no avg to calculate before that
    # these NaN rows will be dropped later
    for h in moving_hrs:
        df[f"{col}_moving_avg_{h}hr"] = df[col].rolling(window=h).mean()

# dropping rows with NaNs from lag and moving average calculations
df_fe = df.dropna().reset_index(drop=True)

# save feature engineering data
df_fe.to_csv("temporalFeaturesDataset/feature_engineered.csv", index=False)
print("Feature engineering complete. Saved to temporalFeaturesDataset/feature_engineered.csv")
