# Apache Spark Big Data Analytics Assignments

Complete implementations, datasets, execution outputs, Spark UI/DAG screenshots, and analytical reports for Assignments 1, 2, and 3 using Apache Spark `3.5.3`.

## Repository Structure

```text
.
├── assignment1_rdd/
│   ├── build.sbt
│   ├── src/main/scala/StudentPerformanceApp.scala
│   ├── outputs/assignment1_output.txt
│   ├── screenshots/
│   └── README.md
├── assignment2_dataframe/
│   ├── data/sales_transactions.csv
│   ├── sales_analysis.py
│   ├── outputs/assignment2_output.txt
│   ├── screenshots/
│   └── README.md
├── assignment3_mllib/
│   ├── data/pima_indians_diabetes.csv
│   ├── diabetes_prediction.py
│   ├── outputs/assignment3_output.txt
│   ├── screenshots/
│   └── README.md
└── README.md
```

## Assignments Summary

| Assignment | Topic | Implementation | Key Results / Highlights |
| :--- | :--- | :--- | :--- |
| [Assignment 1](assignment1_rdd/README.md) | Scala & Distributed RDDs | Scala `2.13.15` + Spark Core `3.5.3` | `Student` entity RDD (4 partitions), filtering/aggregations, lazy evaluation trace, `toDebugString` DAGs, cluster distribution analysis |
| [Assignment 2](assignment2_dataframe/README.md) | Spark DataFrames & Architecture | PySpark `3.5.3` + CSV dataset (`50` txns) | Data cleaning (`5` invalid rows caught), category/product/location BI, `> ₹10,000` filter, RDD (`0.9363s`) vs DataFrame (`0.3631s`), Catalyst plans & Spark UI DAGs |
| [Assignment 3](assignment3_mllib/README.md) | Machine Learning Pipeline (MLlib) | PySpark MLlib `3.5.3` + Pima Diabetes (`768` rows) | Median imputation + `VectorAssembler` + `StandardScaler` pipeline; Logistic Regression, Decision Tree (`80.49%` Acc, `0.8074` F1), Random Forest; predictions on 5 new patients |

## Prerequisites
- **Java:** JDK 17 (required for Spark `3.5.3`)
- **Scala (Assignment 1):** `scala-cli` or `sbt`
- **Python (Assignments 2 & 3):** Python `3.10–3.12` with `pyspark==3.5.3`, `numpy`, `pandas` (plus `setuptools` on Python 3.12+)

## Quick Run Commands

```bash
# Assignment 1 (Scala RDDs)
scala-cli run assignment1_rdd/src/main/scala/StudentPerformanceApp.scala

# Assignment 2 (Spark DataFrames)
python3 assignment2_dataframe/sales_analysis.py

# Assignment 3 (Spark MLlib)
python3 assignment3_mllib/diabetes_prediction.py
```

## Dataset References
- **Assignment 2 Dataset:** `assignment2_dataframe/data/sales_transactions.csv` (custom retail sales transactions CSV with 50 records).
- **Assignment 3 Dataset:** `assignment3_mllib/data/pima_indians_diabetes.csv` — Pima Indians Diabetes Dataset (768 records, original source: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv`).

