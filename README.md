# Urban Sentiment & Mobility Intelligence System  
**MET CS 777 – Big Data Analytics**  
**Team 5 – Tanmay Nihal Harwani, Saurabh Jayant Dipte**

This repository contains the code for our MET CS 777 term project:
we explore how **weather** and **public sentiment** relate to **traffic congestion**
in New York City (2023) using **PySpark**, **MLlib**, and a **Streamlit dashboard**.

---

## 1. Project Structure

```text
Term Project Code/
 ├── README.md
 ├── data/
 │    ├── raw/                        # raw NYC taxi, weather, sentiment files
 │    └── processed/                  # parquet outputs from each ETL/ML step
 ├── src/
 │    ├── etl/
 │    │     ├── 01_load_taxi_data.py
 │    │     ├── 02_weather_ingest.py
 │    │     ├── 03_sentiment_ingest.py
 │    │     └── 04_join_taxi_weather_sentiment.py
 │    └── ml/
 │          └── train_predict_congestion.py
 ├── streamlit_app/
 │    └── app.py
 └── venv311/                         # Python 3.11 virtual environment 
```

---

## 2. Environment Setup 

The project was developed and tested on **macOS** with **local Spark**.

### 2.1 Prerequisites

- macOS 
- [Homebrew](https://brew.sh/)
- Python 3.11
- Git 

Install Homebrew if needed:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

### 2.2 Install Apache Spark

```bash
brew install apache-spark
```



### 2.3 Create and activate virtual environment

From the project root:

```bash
cd "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/Term Project/Term Project Code"

python3.11 -m venv venv311
source venv311/bin/activate
```

(The path above is our local path; adjust if you clone the repo elsewhere.)

### 2.4 Install Python dependencies

With `venv311` activated:

```bash
pip install pyspark==4.0.1
pip install pandas numpy pyarrow
pip install requests python-dotenv
pip install datasets
pip install streamlit plotly
```



---

## 3. How to Run the Code (End‑to‑End)

All commands below assume you are in the project root and your virtual environment is active:

```bash
cd "/path/to/Term Project Code"
source venv311/bin/activate
```

### 3.1 Download – NYC Taxi Data 2023

Download all 12 monthly Yellow Taxi Parquet files into `data/raw/`:

```bash
mkdir -p data/raw
cd data/raw

for m in {01..12}; do
    echo "Downloading yellow_tripdata_2023-$m.parquet ..."
    curl -L -o yellow_tripdata_2023-$m.parquet \
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-$m.parquet"
done
```

### 3.2 ETL Step 1 – Taxi data + congestion metrics

```bash
python src/etl/01_load_taxi_data.py
```

Creates:

```text
data/processed/taxi_hourly_summary_2023_fullyear.parquet
```

This file has `(pickup_month, pickup_hour)` with:
`trip_count`, `avg_distance`, `avg_fare`, `avg_duration_mins`,
`congestion_index`, and normalized `congestion_level`.

### 3.3 ETL Step 2 – Full‑year weather data

```bash
python src/etl/02_weather_ingest.py
```

Uses the **Open-Meteo archive API** to fetch hourly weather for
New York City for all of 2023 and writes:

```text
data/raw/weather_openmeteo_2023.json
data/processed/weather_data_2023_fullyear.parquet
```

The processed file includes `datetime`, `temp`, `humidity`,
`pressure`, `wind_speed`, `hour`, and `month`.

### 3.4 ETL Step 3 – Sentiment by hour (Sentiment140)

```bash
python src/etl/03_sentiment_ingest.py
```

Loads the **Sentiment140** dataset via Hugging Face, maps labels
(positive/neutral/negative) to +1 / 0 / −1, and aggregates average
sentiment by hour of day:

```text
data/processed/sentiment_by_hour.parquet
```

This parquet has 24 rows: `hour`, `avg_sentiment`, `tweet_count`.

### 3.5 ETL Step 4 – Join taxi, weather, and sentiment

```bash
python src/etl/04_join_taxi_weather_sentiment.py
```

Joins:

- taxi summary (month, hour),
- weather aggregation (month, hour),
- sentiment (hour),

to produce a single feature table:

```text
data/processed/final_features_2023.parquet
```

Each row corresponds to `(pickup_month, pickup_hour)` and
contains congestion metrics, weather averages, and sentiment scores.

### 3.6 Train model and compute Urban Mood Index (UMI)

```bash
python src/ml/train_predict_congestion.py
```

This script:

1. Reads `final_features_2023.parquet`.
2. Trains a **Random Forest Regressor** to predict `congestion_level`
   from:
   - `pickup_hour`, `pickup_month`
   - `avg_temp`, `avg_humidity`, `avg_pressure`, `avg_wind_speed`
   - `avg_sentiment_score`
3. Evaluates the model and prints metrics (R², RMSE, MAE).
4. Computes `UMI = avg_sentiment_score - pred_congestion_level`.
5. Saves predictions and UMI to:

```text
data/processed/predicted_congestion_with_umi.parquet
```

You should see output similar to:

```text
Model Performance:
  R²:  0.938
  RMSE: 0.0746
  MAE:  0.0582
```

### 3.7 Launch the Streamlit Dashboard

From the project root:

```bash
cd streamlit_app
source ../venv311/bin/activate         # if not already active
streamlit run app.py
```

Open the browser at:

```text
http://localhost:8501
```

The dashboard lets you:

- Filter by month and hour,
- View KPIs (congestion, UMI, sentiment, temperature),
- Explore hourly patterns with a dual‑axis line chart,
- See a month × hour congestion heatmap,
- Inspect best/worst UMI periods,
- Browse and download the filtered data.

---

If everything runs as described, you will have a full end to end
Spark + ML + dashboard pipeline for exploring how **weather** and
**social mood** relate to **NYC congestion** in 2023.