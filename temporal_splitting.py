import pandas as pd

df = pd.read_csv("temporalFeaturesDataset/feature_engineered.csv", parse_dates=["Datetime"])

# 2004 data fo training
train_df = df[df["Datetime"].dt.year == 2004]

# 2005 data for testing
test_df = df[df["Datetime"].dt.year == 2005]

# save the split data
train_df.to_csv("splitDataset/train_data.csv", index=False)
test_df.to_csv("splitDataset/test_data.csv", index=False)
print("Temporal data splitting complete. Saved to splitDataset/train_data.csv and splitDataset/test_data.csv")
