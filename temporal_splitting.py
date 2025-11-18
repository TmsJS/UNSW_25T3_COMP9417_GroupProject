import pandas as pd

df = pd.read_csv("dataset/temporalFeaturesDataset/feature_engineered.csv", parse_dates=["Datetime"])

# complete 2004 data fo training
train_df = df[df["Datetime"].dt.year == 2004]
# 2004/01 - 2004/9 train data
train_small = train_df[(train_df["Datetime"].dt.month >= 1) & (train_df["Datetime"].dt.month <= 9)]
# 2004/10 - 2004/12 validation data
validation_small = train_df[(train_df["Datetime"].dt.month >= 10) & (train_df["Datetime"].dt.month <= 12)]
# complete 2005 data for testing
test_df = df[df["Datetime"].dt.year == 2005]

# save the split data
train_df.to_csv("dataset/splitDataset/train_data.csv", index=False)
test_df.to_csv("dataset/splitDataset/test_data.csv", index=False)
train_small.to_csv("dataset/splitDataset/train_2004_01_09.csv", index=False)
validation_small.to_csv("dataset/splitDataset/val_2004_10_12.csv", index=False)
print("Temporal data splitting complete. Saved to")
print("dataset/splitDataset/train_data.csv")
print("dataset/splitDataset/test_data.csv")
print("dataset/splitDataset/train_2004_01_09.csv")
print("dataset/splitDataset/val_2004_10_12.csv")
