# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

## Overview
This PySpark MLlib project builds an end-to-end, reproducible machine learning pipeline to predict diabetes risk from patient clinical measurements using the Pima Indians Diabetes Dataset. It compares three classification algorithms—Logistic Regression, Decision Tree Classifier, and Random Forest Classifier—evaluates them across four standard metrics plus AUC-ROC, selects the best model, and predicts outcomes for new patient records.

## Project Structure
- `data/pima_indians_diabetes.csv` — Pima Indians Diabetes Dataset (768 patient records, 8 medical features + binary `Outcome` label).
  - Original dataset URL: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv` (sourced from the UCI / NIDDK Pima Indians Diabetes Database).
- `diabetes_prediction.py` — Complete Spark MLlib preprocessing, pipeline, training, evaluation, and inference script.
- `outputs/assignment3_output.txt` — Full training logs, confusion matrices, performance table, and new-patient predictions.
- `screenshots/` — Spark Web UI screenshots for MLlib execution stages and DAGs.

## How to Run
```bash
python3 assignment3_mllib/diabetes_prediction.py
```
To keep the Spark Web UI (`http://localhost:4040`) alive for 30 seconds after execution:
```bash
python3 assignment3_mllib/diabetes_prediction.py --keep-ui 30
```

---

## Data Preprocessing & Pipeline Design

### 1. Missing & Medically Invalid Values
- **Explicit NULLs:** `0` across all 9 columns.
- **Medically Invalid Zero Values Identified:** In clinical measurements, zero is physiologically impossible for:
  - `Glucose`: `5` zeros
  - `BloodPressure`: `35` zeros
  - `SkinThickness`: `227` zeros
  - `Insulin`: `374` zeros
  - `BMI`: `11` zeros
- **Handling Strategy:** Zero values in those 5 attributes are converted to `NULL` and imputed using MLlib's **`Imputer(strategy="median")`** fitted strictly on the training split (`645` train / `123` test via `randomSplit([0.8, 0.2], seed=42)`) to prevent data leakage.

### 2. Spark MLlib Pipeline Stages
1. `Imputer` — Replaces missing values with training-set medians (`*_imputed`).
2. `VectorAssembler` — Combines the 8 clinical features into `raw_features`.
3. `StandardScaler(withMean=True, withStd=True)` — Standardizes features into the `features` vector column.
4. `Classifier` — `LogisticRegression`, `DecisionTreeClassifier`, or `RandomForestClassifier` predicting `Outcome`.

---

## Performance Comparison Table

Evaluated on the held-out test set (`123` patients):

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7967 | 0.7949 | 0.7967 | 0.7884 | **0.8640** |
| **Decision Tree Classifier** | **0.8049** | **0.8139** | **0.8049** | **0.8074** | 0.8265 |
| Random Forest Classifier | 0.7805 | 0.7768 | 0.7805 | 0.7715 | 0.8593 |

- **Best-Performing Model (by F1-Score & Accuracy):** **Decision Tree Classifier** (`Accuracy = 80.49%`, `Precision = 0.8139`, `Recall = 0.8049`, `F1-Score = 0.8074`).

### Confusion Matrices (Test Set, `N = 123`)
- **Decision Tree Classifier:** `TN = 65`, `FP = 15`, `FN = 9`, `TP = 34` (strongest positive-class recall: `34 / 43 = 79.1%` of diabetic patients detected).
- **Logistic Regression:** `TN = 73`, `FP = 7`, `FN = 18`, `TP = 25` (highest specificity and highest overall `AUC-ROC = 0.8640`).
- **Random Forest Classifier:** `TN = 72`, `FP = 8`, `FN = 19`, `TP = 24` (`AUC-ROC = 0.8593`).

---

## Prediction Results for New Patient Records

Using the selected **Decision Tree Classifier** pipeline:

| Patient | Pregnancies | Glucose | BMI | Age | Predicted Label | Predicted Status | Class Probability `[P(0), P(1)]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1 | 92 | 24.5 | 24 | `0.0` | **Non-Diabetic** | `[0.9913, 0.0087]` |
| 2 | 6 | 168 | 36.2 | 49 | `1.0` | **Diabetic** | `[0.1299, 0.8701]` |
| 3 | 2 | 118 | 29.4 | 34 | `1.0` | **Diabetic** | `[0.4000, 0.6000]` |
| 4 | 8 | 185 | 39.8 | 55 | `1.0` | **Diabetic** | `[0.1299, 0.8701]` |
| 5 | 0 | 102 | 22.1 | 22 | `0.0` | **Non-Diabetic** | `[0.9913, 0.0087]` |

---

## Brief Interpretation of Results
1. **Model Trade-offs:** On this 80/20 split (`123` test records), the **Decision Tree (`maxDepth=5`)** achieved the highest Accuracy (`80.49%`) and F1-Score (`0.8074`) because it captured non-linear clinical threshold splits (e.g., high `Glucose` combined with elevated `BMI` and `Age`) and missed fewer diabetic patients (`FN = 9` vs. `18–19` for the other two models—crucial in healthcare screening). Meanwhile, **Logistic Regression** (`0.8640`) and **Random Forest** (`0.8593`) achieved stronger **AUC-ROC**, showing smoother probability ranking across decision thresholds.
2. **Impact of Preprocessing:** Imputing the `374` missing `Insulin` zeros and `227` missing `SkinThickness` zeros inside the `Pipeline` prevented artificial zero-clusters from skewing distance/scale estimates and ensured Patient 3 (submitted with `Insulin = 0.0`) was automatically imputed cleanly during inference.
3. **Clinical Sanity Check on New Patients:** Young patients with normal glucose and BMI (Patients 1 and 5: Glucose `92–102`, BMI `22.1–24.5`) are predicted **Non-Diabetic** with `99.1%` confidence, whereas older patients with elevated glucose and obesity (Patients 2 and 4: Glucose `168–185`, BMI `36.2–39.8`) are flagged **Diabetic** with `87.0%` confidence.

---

## Task 11: How Spark MLlib Supports Distributed Machine Learning & Scalability

1. **Unified DataFrame-Based Pipeline API:** Spark MLlib (`pyspark.ml`) operates natively on distributed Spark DataFrames rather than single-node NumPy arrays. `Transformer`s (`VectorAssembler`, fitted `ImputerModel`, `StandardScalerModel`) and `Estimator`s (`LogisticRegression`, `RandomForestClassifier`) compose into a single serializable `Pipeline` that executes across cluster partitions via Catalyst and Tungsten.
2. **Distributed Optimization in Linear Models:** `LogisticRegression` computes gradients across all data partitions in parallel using `treeAggregate`—executors evaluate local partition gradients and combine them hierarchically across tree levels before updating weights via L-BFGS on the Driver, avoiding single-node bottlenecks.
3. **Parallel Tree & Ensemble Learning (`PLANET` Architecture):** `DecisionTreeClassifier` and `RandomForestClassifier` discretize continuous features into quantile bins and distribute histogram accumulation across partitions. In Random Forest, multiple trees are trained concurrently by level across executor cores without copying the dataset to every node.
4. **Vectorized Storage & Lazy Evaluation:** Sparse/dense MLlib vectors (`DenseVector`/`SparseVector`) minimize memory footprint, and DataFrame caching (`train_df.cache()`) keeps preprocessed partitions pinned in executor memory across iterative optimization epochs.

### Spark UI Screenshots
- [Spark UI Jobs Overview](screenshots/a3_spark_ui_jobs.png)
- [Job DAG Visualization](screenshots/a3_job_dag.png)
- [Spark UI Stages](screenshots/a3_spark_ui_stages.png)

