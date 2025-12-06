from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark = (
    SparkSession.builder
    .appName("Train_Predict_Congestion_Level")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

data_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/final_features_2023.parquet"
)
print("Reading final feature data from:", data_path)
df = spark.read.parquet(data_path)

print(f"Loaded {df.count():,} rows with columns: {df.columns}")

#  Feature selection and target
feature_cols = [
    "pickup_hour",
    "pickup_month",
    "avg_temp",
    "avg_humidity",
    "avg_pressure",
    "avg_wind_speed",
    "avg_sentiment_score"
]
target_col = "congestion_level"

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
data = assembler.transform(df).select(
    "pickup_month", "pickup_hour",
    "avg_sentiment_score", "congestion_level",
    "avg_temp", "avg_humidity", "avg_pressure", "avg_wind_speed", "features"
)

train, test = data.randomSplit([0.7, 0.3], seed=42)
print(f"Split: {train.count()} train / {test.count()} test rows")

#  Random Forest Regression
rf = RandomForestRegressor(featuresCol="features", labelCol=target_col, numTrees=100, seed=42)
rf_model = rf.fit(train)
preds = rf_model.transform(test).withColumnRenamed("prediction", "pred_congestion_level")

#  Evaluation
evaluator = RegressionEvaluator(labelCol=target_col, predictionCol="pred_congestion_level", metricName="r2")
r2 = evaluator.evaluate(preds)
rmse = RegressionEvaluator(labelCol=target_col, predictionCol="pred_congestion_level", metricName="rmse").evaluate(preds)
mae = RegressionEvaluator(labelCol=target_col, predictionCol="pred_congestion_level", metricName="mae").evaluate(preds)

print(f"\nModel Performance:")
print(f"  R²:  {r2:.3f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAE:  {mae:.4f}")

#  Feature Importances
print("\nFeature Importances (by RF):")
for fname, imp in zip(feature_cols, rf_model.featureImportances):
    print(f"  {fname:20s}: {imp:.3f}")

# Computing Urban Mood Index (UMI)
with_umi = preds.withColumn(
    "UMI", F.col("avg_sentiment_score") - F.col("pred_congestion_level")
)

with_umi_out = with_umi.select(
    "pickup_month", "pickup_hour",
    "avg_sentiment_score", "congestion_level", "pred_congestion_level",
    "avg_temp", "avg_humidity", "avg_pressure", "avg_wind_speed",
    "UMI"
)

print("\nSample predictions with UMI:")
with_umi_out.show(10)

output_path = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/predicted_congestion_with_umi.parquet"
)
with_umi_out.write.mode("overwrite").parquet(output_path)
print(f"\n Predictions+UMI saved to:\n   {output_path}")

# months_all = with_umi_out.select("pickup_month").distinct().orderBy("pickup_month").rdd.flatMap(lambda x: x).collect()
# print("All unique pickup_month:", months_all)
# for m in months_all:
#     hours = with_umi_out.filter(F.col("pickup_month") == m).select("pickup_hour").distinct().orderBy("pickup_hour").rdd.flatMap(lambda x: x).collect()
#     print(f"pickup_hours for month {m}:", hours)
# print("Rows total:", with_umi_out.count())