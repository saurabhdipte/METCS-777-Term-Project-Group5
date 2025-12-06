from pyspark.sql import SparkSession, functions as F

# Spark Session

spark = (
    SparkSession.builder
    .appName("Join_Taxi_Weather_Sentiment_2023")
    .config("spark.driver.memory", "6g")
    .config("spark.executor.memory", "6g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

#  Define absolute paths to processed data

taxi_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/"
    "taxi_hourly_summary_2023_fullyear.parquet"
)

weather_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code//data/processed/"
    "weather_data_2023_fullyear.parquet"
)

sentiment_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/"
    "sentiment_by_hour.parquet"
)

print(" Taxi path:     ", taxi_path)
print(" Weather path:  ", weather_path)
print(" Sentiment path:", sentiment_path)



taxi_df = spark.read.parquet(taxi_path)
weather_df = spark.read.parquet(weather_path)
sent_df = spark.read.parquet(sentiment_path)

print(f"Taxi rows:     {taxi_df.count():,}")
print(f"Weather rows:  {weather_df.count():,}")
print(f"Sentiment rows:{sent_df.count():,}")

# Aggregate weather to month + hour

weather_agg = (
    weather_df.groupBy("month", "hour")
    .agg(
        F.avg("temp").alias("avg_temp"),
        F.avg("humidity").alias("avg_humidity"),
        F.avg("pressure").alias("avg_pressure"),
        F.avg("wind_speed").alias("avg_wind_speed"),
    )
    .withColumnRenamed("month", "weather_month")
    .withColumnRenamed("hour", "weather_hour")
)

print(f"Weather aggregated rows (month x hour): {weather_agg.count():,}")


#  Prepare sentiment

sent_df = (
    sent_df
    .withColumnRenamed("hour", "sent_hour")
    .withColumnRenamed("avg_sentiment", "avg_sentiment_score")
)


#  Join Taxi + Weather + Sentiment
joined = (
    taxi_df
    .join(
        weather_agg,
        (taxi_df.pickup_month == weather_agg.weather_month) &
        (taxi_df.pickup_hour == weather_agg.weather_hour),
        how="left",
    )
    .join(
        sent_df,
        taxi_df.pickup_hour == sent_df.sent_hour,
        how="left",
    )
)

# Drop duplicate key columns from weather/sentiment
joined = (
    joined
    .drop("weather_month", "weather_hour", "sent_hour")
)

joined = joined.select(
    "pickup_month",
    "pickup_hour",
    "trip_count",
    "avg_distance",
    "avg_fare",
    "avg_duration_mins",
    "congestion_index",
    "congestion_level",
    "avg_temp",
    "avg_humidity",
    "avg_pressure",
    "avg_wind_speed",
    "avg_sentiment_score",
    "tweet_count",
)

print(f"\nFinal joined feature rows: {joined.count():,}")
joined.show(10)


output_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/"
    "final_features_2023.parquet"
)

joined.write.mode("overwrite").parquet(output_path)
print(f"\n Final feature dataset saved to:\n   {output_path}")