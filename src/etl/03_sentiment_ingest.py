import os
import pandas as pd
from datasets import load_dataset

# Load Sentiment140 from Hugging Face
print(" Loading Sentiment140 dataset from Hugging Face")
ds = load_dataset("sentiment140")

train_ds = ds["train"]
print(f" Loaded {len(train_ds):,} tweets from Sentiment140")

# print("Columns in dataset:", train_ds.column_names)

pdf = train_ds.to_pandas()

#  Map sentiment labels to numeric scores

# 0 = negative, 2 = neutral, 4 = positive
label_col_candidates = [c for c in pdf.columns if "polarity" in c or "sentiment" in c]
if not label_col_candidates:
    raise ValueError(" Could not find a sentiment/polarity column in Sentiment140.")
label_col = label_col_candidates[0]

print(f"Using sentiment label column: {label_col}")

def map_sentiment(val):
    # adjust based on actual label encoding
    if val in [4, "4", "positive"]:
        return 1.0
    elif val in [2, "2", "neutral"]:
        return 0.0
    else:  # 0 or others → negative
        return -1.0

pdf["sentiment_score"] = pdf[label_col].apply(map_sentiment)


#  Extract hour of day

date_col_candidates = [c for c in pdf.columns if "date" in c.lower()]
if date_col_candidates:
    date_col = date_col_candidates[0]
    print(f"Using date column: {date_col}")
    pdf["datetime"] = pd.to_datetime(pdf[date_col], errors="coerce")
    pdf["hour"] = pdf["datetime"].dt.hour
else:
    # If no date column is present, we simulate hour buckets uniformly
    print("️ No date column found; assigning pseudo-random hours 0-23 for analysis.")
    pdf["hour"] = (pdf.index % 24)

# Drop rows with missing hour
pdf = pdf.dropna(subset=["hour"])
pdf["hour"] = pdf["hour"].astype(int)


# Aggregate average sentiment by hour of day

sentiment_by_hour = (
    pdf.groupby("hour")["sentiment_score"]
    .agg(["mean", "count"])
    .reset_index()
    .rename(columns={"mean": "avg_sentiment", "count": "tweet_count"})
    .sort_values("hour")
)

print("\n Sentiment by hour (0-23):")
print(sentiment_by_hour)


# Save to processed Parquet

os.makedirs("data/processed", exist_ok=True)
output_path = "data/processed/sentiment_by_hour.parquet"

sentiment_by_hour.to_parquet(output_path, index=False)
print(f"\nSentiment-by-hour data saved to:\n   {output_path}")