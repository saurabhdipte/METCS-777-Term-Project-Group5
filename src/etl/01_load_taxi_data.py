from pyspark.sql import SparkSession, functions as F


# Create Spark Session

spark = (
    SparkSession.builder
    .appName("ETL_NYCTaxi_2023_FullYear_Local")
    # Resources:
    .config("spark.driver.memory", "12g")        # use up to 12 GB for driver
    .config("spark.executor.memory", "12g")      # use up to 12 GB for executors
    .config("spark.executor.cores", "4")         # use up to 4 CPU cores
    .config("spark.sql.shuffle.partitions", "4") # minimize shuffle overhead
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)


#  Read all 2023 monthly Parquet files

data_path = "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/Term Project/Term Project Code/data/raw/yellow_tripdata_2023-*.parquet"

print(" Reading all 2023 NYC Yellow‑Taxi Parquet files ...")
df = spark.read.parquet(data_path)
print(f" Loaded {df.count():,} raw trip records from all 2023 monthly files.")


#  Compute trip duration (minutes)

df = df.withColumn(
    "trip_duration_mins",
    (F.unix_timestamp("tpep_dropoff_datetime") -
     F.unix_timestamp("tpep_pickup_datetime")) / 60
)


# Filter out invalid / extreme records

df_clean = (
    df.filter(
        (F.col("fare_amount") >= 3) &
        (F.col("fare_amount") <= 200) &
        (F.col("trip_distance") >= 1) &
        (F.col("trip_distance") <= 50) &
        (F.col("trip_duration_mins") >= 2) &
        (F.col("trip_duration_mins") <= 120) &
        (F.col("tolls_amount") >= 0)
    )
    .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
    .withColumn("pickup_month", F.month("tpep_pickup_datetime"))
)

print(f"After cleaning: {df_clean.count():,} valid trips remain.")


# Aggregate by Month + Hour

agg_df = (
    df_clean.groupBy("pickup_month", "pickup_hour")
    .agg(
        F.count("*").alias("trip_count"),
        F.avg("trip_distance").alias("avg_distance"),
        F.avg("fare_amount").alias("avg_fare"),
        F.avg("trip_duration_mins").alias("avg_duration_mins")
    )
    .orderBy("pickup_month", "pickup_hour")
)

# Congestion Metrics:  Index + Normalized Level

agg_df = agg_df.withColumn(
    "congestion_index",
    (F.col("trip_count") * F.col("avg_duration_mins")) / F.col("avg_distance")
)

# Normalize 0–1 scale
min_val = agg_df.agg(F.min("congestion_index")).first()[0]
max_val = agg_df.agg(F.max("congestion_index")).first()[0]
agg_df = agg_df.withColumn(
    "congestion_level",
    (F.col("congestion_index") - F.lit(min_val)) / (F.lit(max_val - min_val))
)


agg_df = agg_df.repartition(4)


# Save Final Processed Dataset

output_path = "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/Term Project/Term Project Code/data/processed/taxi_hourly_summary_2023_fullyear.parquet"
agg_df.write.mode("overwrite").parquet(output_path)

print(f"\n Full‑year hourly summary (with congestion metrics) saved to:\n   {output_path}")


# Preview (Top 10 Rows)

agg_df.show(10)