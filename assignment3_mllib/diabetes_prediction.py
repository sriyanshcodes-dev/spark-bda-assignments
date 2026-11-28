import argparse
import os
import sys
import time

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when


def evaluate_predictions(predictions, label_col="Outcome"):
    """Compute Accuracy, Weighted Precision, Weighted Recall, F1-score, and AUC-ROC."""
    acc_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="accuracy"
    )
    prec_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="weightedPrecision"
    )
    rec_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="weightedRecall"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="f1"
    )
    auc_eval = BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    return {
        "accuracy": acc_eval.evaluate(predictions),
        "precision": prec_eval.evaluate(predictions),
        "recall": rec_eval.evaluate(predictions),
        "f1": f1_eval.evaluate(predictions),
        "auc_roc": auc_eval.evaluate(predictions),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Assignment 3: Healthcare Diabetes Prediction using Spark MLlib"
    )
    parser.add_argument(
        "--keep-ui",
        type=int,
        default=0,
        help="Seconds to keep SparkContext alive after completion for Spark UI inspection",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "pima_indians_diabetes.csv")

    spark = (
        SparkSession.builder.appName(
            "Assignment 3 - Healthcare Disease Prediction (Spark MLlib)"
        )
        .master("local[*]")
        .config("spark.ui.enabled", "true")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("=" * 84)
        print("ASSIGNMENT 3: HEALTHCARE DIABETES PREDICTION USING APACHE SPARK MLLIB")
        print("=" * 84)
        print(f"Spark Version : {spark.version}")
        print(f"Master        : {spark.sparkContext.master}")
        print(f"Spark Web UI  : {spark.sparkContext.uiWebUrl}")
        print(f"Dataset Path  : {csv_path}")

        # ---------------------------------------------------------------------
        # Task 1 & 2: Load dataset into a Spark DataFrame
        # ---------------------------------------------------------------------
        df = spark.read.csv(csv_path, header=True, inferSchema=True)

        print("\n--- [Task 2] Dataset Schema & Summary ---")
        df.printSchema()
        print(f"Total Patient Records : {df.count()}")
        print("Class Distribution (0 = Non-Diabetic, 1 = Diabetic):")
        df.groupBy("Outcome").count().orderBy("Outcome").show()
        print("Sample Records:")
        df.show(5, truncate=False)

        # ---------------------------------------------------------------------
        # Task 3: Data Preprocessing
        # ---------------------------------------------------------------------
        print("\n--- [Task 3] Data Preprocessing: Missing & Invalid Zero Values ---")
        null_counts = df.select(
            [count(when(col(c).isNull(), c)).alias(c) for c in df.columns]
        )
        print("Explicit NULL Counts:")
        null_counts.show(truncate=False)

        # In Pima Indians Diabetes data, 0 is medically invalid for these 5 attributes
        zero_invalid_cols = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        ]
        zero_counts = df.select(
            [count(when(col(c) == 0, c)).alias(c) for c in zero_invalid_cols]
        )
        print("Medically Invalid Zero Counts (treated as missing):")
        zero_counts.show(truncate=False)

        # Replace 0 with NULL in invalid medical columns so Imputer handles them cleanly
        cleaned_df = df
        for c in zero_invalid_cols:
            cleaned_df = cleaned_df.withColumn(
                c, when(col(c) == 0, None).otherwise(col(c).cast("double"))
            )

        feature_cols = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ]
        print(f"Input Features ({len(feature_cols)}): {feature_cols}")
        print("Target Class   : Outcome (0 = Non-Diabetic, 1 = Diabetic)")

        # Cast remaining numeric columns to double for Imputer/VectorAssembler compatibility
        for c in ["Pregnancies", "DiabetesPedigreeFunction", "Age"]:
            cleaned_df = cleaned_df.withColumn(c, col(c).cast("double"))

        # ---------------------------------------------------------------------
        # Task 6: Split the dataset into training and testing subsets (80/20)
        # ---------------------------------------------------------------------
        train_df, test_df = cleaned_df.randomSplit([0.8, 0.2], seed=42)
        train_df = train_df.cache()
        test_df = test_df.cache()
        print(
            f"\n--- [Task 6] Train/Test Split (80/20) ---\n  Training Records : {train_df.count()}\n  Testing Records  : {test_df.count()}"
        )

        # ---------------------------------------------------------------------
        # Task 4 & 5: Construct MLlib Pipelines for 3 Classification Algorithms
        # ---------------------------------------------------------------------
        imputed_cols = [f"{c}_imputed" for c in zero_invalid_cols]
        imputer = Imputer(
            inputCols=zero_invalid_cols,
            outputCols=imputed_cols,
            strategy="median",
        )

        assembled_inputs = [
            "Pregnancies",
            "Glucose_imputed",
            "BloodPressure_imputed",
            "SkinThickness_imputed",
            "Insulin_imputed",
            "BMI_imputed",
            "DiabetesPedigreeFunction",
            "Age",
        ]
        assembler = VectorAssembler(
            inputCols=assembled_inputs, outputCol="raw_features"
        )
        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withMean=True,
            withStd=True,
        )

        # Show sample MLlib formatted records (features vector + label)
        prep_pipeline = Pipeline(stages=[imputer, assembler, scaler])
        prep_model = prep_pipeline.fit(train_df)
        mllib_formatted = prep_model.transform(train_df).select(
            "features", col("Outcome").alias("label")
        )
        print("\n--- [Task 3.4] Sample Spark MLlib Format (features vector + label) ---")
        mllib_formatted.show(5, truncate=False)

        models = {
            "Logistic Regression": LogisticRegression(
                featuresCol="features",
                labelCol="Outcome",
                maxIter=100,
                regParam=0.01,
            ),
            "Decision Tree Classifier": DecisionTreeClassifier(
                featuresCol="features",
                labelCol="Outcome",
                maxDepth=5,
                seed=42,
            ),
            "Random Forest Classifier": RandomForestClassifier(
                featuresCol="features",
                labelCol="Outcome",
                numTrees=100,
                maxDepth=6,
                seed=42,
            ),
        }

        # ---------------------------------------------------------------------
        # Task 7 & 8: Train, Evaluate, and Compare Performance Measures
        # ---------------------------------------------------------------------
        print("\n--- [Task 7 & 8] Training & Evaluating MLlib Models ---")
        results = []
        trained_pipelines = {}

        for name, classifier in models.items():
            t0 = time.perf_counter()
            pipeline = Pipeline(stages=[imputer, assembler, scaler, classifier])
            fitted_model = pipeline.fit(train_df)
            preds = fitted_model.transform(test_df)
            metrics = evaluate_predictions(preds, label_col="Outcome")
            elapsed = time.perf_counter() - t0

            trained_pipelines[name] = fitted_model
            results.append((name, metrics, elapsed, preds))

            print(f"\n  [{name}] (Train+Eval Time: {elapsed:.2f}s)")
            print("  Confusion Matrix (Outcome vs prediction):")
            preds.groupBy("Outcome", "prediction").count().orderBy(
                "Outcome", "prediction"
            ).show()

        print("\n" + "=" * 84)
        print("PERFORMANCE COMPARISON TABLE")
        print("=" * 84)
        print(
            f"{'Model':<28} | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8} | {'AUC-ROC':>8}"
        )
        print("-" * 84)
        for name, m, _, _ in results:
            print(
                f"{name:<28} | {m['accuracy']:>8.4f} | {m['precision']:>9.4f} | {m['recall']:>8.4f} | {m['f1']:>8.4f} | {m['auc_roc']:>8.4f}"
            )
        print("=" * 84)

        # ---------------------------------------------------------------------
        # Task 9: Identify the best-performing model
        # ---------------------------------------------------------------------
        best_name, best_metrics, _, _ = max(
            results, key=lambda item: (item[1]["f1"], item[1]["accuracy"])
        )
        best_model = trained_pipelines[best_name]
        print(
            f"\n--- [Task 9] Best-Performing Model ---\n"
            f"  Selected Model : {best_name}\n"
            f"  Accuracy       : {best_metrics['accuracy']:.4f} ({best_metrics['accuracy']*100:.2f}%)\n"
            f"  Precision      : {best_metrics['precision']:.4f}\n"
            f"  Recall         : {best_metrics['recall']:.4f}\n"
            f"  F1-Score       : {best_metrics['f1']:.4f}\n"
            f"  AUC-ROC        : {best_metrics['auc_roc']:.4f}"
        )

        # ---------------------------------------------------------------------
        # Task 10: Predict diabetes status for new patient records
        # ---------------------------------------------------------------------
        print("\n--- [Task 10] Predictions for New Patient Records ---")
        new_patients_data = [
            (1.0, 92.0, 68.0, 22.0, 85.0, 24.5, 0.25, 24.0),   # Low risk
            (6.0, 168.0, 84.0, 35.0, 210.0, 36.2, 0.78, 49.0), # High risk
            (2.0, 118.0, 72.0, 28.0, 0.0, 29.4, 0.42, 34.0),   # Borderline with missing insulin (0)
            (8.0, 185.0, 88.0, 40.0, 260.0, 39.8, 1.15, 55.0), # Very high risk
            (0.0, 102.0, 64.0, 18.0, 70.0, 22.1, 0.19, 22.0),  # Low risk
        ]
        new_patients_df = spark.createDataFrame(new_patients_data, feature_cols)
        new_preds = best_model.transform(new_patients_df).withColumn(
            "Predicted_Status",
            when(col("prediction") == 1.0, "Diabetic").otherwise("Non-Diabetic"),
        )
        new_preds.select(
            "Pregnancies",
            "Glucose",
            "BMI",
            "Age",
            "prediction",
            "Predicted_Status",
            "probability",
        ).show(truncate=False)

        if args.keep_ui > 0:
            print(
                f"\n[Spark UI] Keeping SparkContext alive for {args.keep_ui} seconds at {spark.sparkContext.uiWebUrl} ..."
            )
            time.sleep(args.keep_ui)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
