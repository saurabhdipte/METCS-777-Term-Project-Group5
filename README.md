# Urban Sentiment & Mobility Intelligence System  
**MET CS 777 – Big Data Analytics**  
**Team 5 – Tanmay Nihal Harwani, Saurabh Jayant Dipte**

---

This repository contains code, data processing scripts, results, and a live dashboard for our project exploring how **weather** and **public sentiment** affect **traffic congestion** in New York City (2023). Our stack is **PySpark**, **MLlib**, and a **Streamlit dashboard**.

---

## 1. Project Structure

```text
Term Project Code/
 ├── README.md
 ├── data/
 │    ├── raw/                        # raw taxi, weather, sentiment input files
 │    └── processed/                  # Parquet outputs from each pipeline step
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

## 2. Environment Setup (macOS)



### Prerequisites
- macOS
- [Homebrew](https://brew.sh/)
- Python 3.11
- Git

**Install Homebrew:**
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

**Install Apache Spark:**
```bash
brew install apache-spark
```

**Set up Python & venv:**
```bash
cd "/path/to/Term Project Code"
python3.11 -m venv venv311
source venv311/bin/activate
```

**Install packages:**
```bash
pip install pyspark==4.0.1
pip install pandas numpy pyarrow
pip install requests python-dotenv
pip install datasets
pip install streamlit plotly
```

---

## 3. How to Run the Code

All commands assume you are in the project root with venv active.

### 3.1 [One-time] Download NYC Taxi Data

```bash
mkdir -p data/raw
cd data/raw
for m in {01..12}; do
    curl -L -o yellow_tripdata_2023-$m.parquet \
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-$m.parquet"
done
cd ../..
```

### 3.2 Data Processing Pipeline

**Step 1: Clean & aggregate taxi data**  
```bash
python src/etl/01_load_taxi_data.py
```
Output:  
`data/processed/taxi_hourly_summary_2023_fullyear.parquet`

**Step 2: Get & aggregate weather (Open-Meteo, full year)**  
```bash
python src/etl/02_weather_ingest.py
```
Output:  
`data/processed/weather_data_2023_fullyear.parquet`

**Step 3: Aggregate Sentiment140 by hour**  
```bash
python src/etl/03_sentiment_ingest.py
```
Output:  
`data/processed/sentiment_by_hour.parquet`

**Step 4: Merge all features**  
```bash
python src/etl/04_join_taxi_weather_sentiment.py
```
Output:  
`data/processed/final_features_2023.parquet`

**Step 5: Train ML model, predict congestion, compute UMI**  
```bash
python src/ml/train_predict_congestion.py
```
Output:  
`data/processed/predicted_congestion_with_umi.parquet`

### 3.3 Run the Dashboard

```bash
cd streamlit_app
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501)

---

## 4. Dataset Description

### • **Taxi Data**  
**Source:** Official 2023 NYC Yellow Taxi Parquet (one file per month, public from TLC)  
**Cleaning:** Removed trips with negative/zero fare (`fare_amount`), short/long trips (via `trip_distance` and duration), negative tolls  
**Aggregation:** For each hour × month cell  
**Columns:**
- `pickup_month` (1–12)
- `pickup_hour` (0–23)
- `trip_count`
- `avg_distance`
- `avg_fare`
- `avg_duration_mins`
- `congestion_index = trip_count * avg_duration_mins / avg_distance`
- `congestion_level` (normalized [0, 1])

### • **Weather Data**  
**Source:** Open-Meteo API, hourly weather for NYC in 2023  
**Aggregation:** Averaged by hour and month, paired to taxi hours  
**Columns:**
- `month`, `hour`
- `avg_temp` (°C)
- `avg_humidity` (%)
- `avg_pressure` (hPa)
- `avg_wind_speed` (km/h)

### • **Sentiment Data**  
**Source:** Sentiment140 (Hugging Face)  
**Process:**  
- Mapped polarity to −1 (neg), 0 (neutral), +1 (pos)  
- Grouped by hour of day  
**Columns:**
- `hour` (0–23)
- `avg_sentiment_score`
- `tweet_count`

### • **Merged Feature Table**  
Created by joining taxi ↔ weather on (month, hour), and then sentiment on hour  
**Columns:**
- `pickup_month`, `pickup_hour`
- `trip_count`, `avg_distance`, `avg_fare`, `avg_duration_mins`
- `congestion_index`, `congestion_level`
- `avg_temp`, `avg_humidity`, `avg_pressure`, `avg_wind_speed`
- `avg_sentiment_score`, `tweet_count`

### • **Modeling Results Table**  
Trained using Random Forest Regressor  
**Input features:**  
- `pickup_hour`, `pickup_month`
- `avg_temp`, `avg_humidity`, `avg_pressure`, `avg_wind_speed`
- `avg_sentiment_score`
**Target:** `congestion_level`
**Output columns:**  
- `pred_congestion_level`
- `UMI = avg_sentiment_score - pred_congestion_level`

---

## 5. Results & Visualizations

### **Model Metrics**
**Random Forest Results:**  
- **R² ~ 0.94**
- **RMSE ~ 0.075**
- **MAE ~ 0.058**

Feature importances show:
- **pickup_hour** is the strongest predictor
- Sentiment and humidity are also important drivers

### **Visualization Highlights**  

- **Line Chart:**  
  - Congestion, UMI, sentiment, and temperature by hour.  
    - Congestion and negative UMI align at rush hours.

![img.png](img.png)



- **Congestion Heatmap (Month × Hour):**  
  - Red “bands” show evening congestion peaking in all months.
  - Early morning and late night show lighter colors (lower congestion).
  - Missing slots due to cleaning—shows realistic data sparsity.

![img_1.png](img_1.png)



- **Urban Mood Index (UMI): Best & Worst Periods:**  
  - Best UMI: late night / early morning (low congestion, positive sentiment)
  - Worst UMI: rush hours in winter/late autumn (high congestion, negative mood)
  - UMI plots blend predicted congestion and public mood into a single interpretable “city stress” score.


![img_2.png](img_2.png)       ![img_3.png](img_3.png)



---

## 6. Interpretation & Key Takeaways

- **Pickup hour** is fundamental: congestion cycles dominate daily patterns.
- **Negative sentiment** and high congestion always coincide at busy times.
- **Weather** especially humidity modulates demand.
- **UMI** provides an intuitive, summary view of collective “city stress.” The lowest UMI hours are during busy, grumpy city times, the highest UMI are calm, late-night or early-morning slots.
- **Dashboard** enables interactive exploration and 'what-if' analysis for smart city planning.

---

**All code, Parquet files, and the Streamlit dashboard are included and reproducible as described above.**