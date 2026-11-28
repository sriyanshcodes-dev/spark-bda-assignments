# Assignment 2: Sales Data Processing and Business Intelligence Using Spark DataFrames

## Overview
This PySpark application analyzes retail store transaction records using Apache Spark DataFrames and Spark SQL. It covers CSV ingestion, schema inspection, missing/invalid value detection and cleaning, business aggregations, RDD vs. DataFrame benchmarking, Catalyst query optimization plans, and Spark UI DAG inspection.

## Project Structure
- `data/sales_transactions.csv` — Retail sales dataset (50 raw transactions across 6 Indian cities and 5 categories, including 5 intentionally invalid/incomplete records for data-quality validation).
- `sales_analysis.py` — PySpark DataFrame & RDD comparison script covering all tasks 1–7.
- `outputs/assignment2_output.txt` — Complete console output and Catalyst execution plans.
- `screenshots/` — Live Spark UI and SQL/DAG Visualization screenshots.

## Dataset Schema (`sales_transactions.csv`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `Transaction_ID` | `string` | Unique transaction identifier (`TXN001`–`TXN050`) |
| `Product_Name` | `string` | Product sold |
| `Category` | `string` | Product category (`Electronics`, `Appliances`, `Furniture`, `Accessories`, `Stationery`) |
| `Store_Location` | `string` | Store city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Chennai`, `Pune`) |
| `Quantity_Sold` | `integer` | Units sold in the transaction |
| `Unit_Price` | `integer` | Price per unit in INR (₹) |
| `Transaction_Date` | `date` | Transaction date (`YYYY-MM-DD`) |

## How to Run
```bash
python3 assignment2_dataframe/sales_analysis.py
```
To keep the Spark Web UI (`http://localhost:4040`) alive for 30 seconds after execution:
```bash
python3 assignment2_dataframe/sales_analysis.py --keep-ui 30
```

---

## Analytical Results Summary

### Data Quality Validation (Task 3.2)
- **Raw Records:** `50`
- **Invalid / Incomplete Records Identified & Filtered (`5`):**
  - `TXN041`: Missing `Store_Location` (`NULL`)
  - `TXN042`: Invalid negative `Quantity_Sold` (`-2`)
  - `TXN043`: Missing `Quantity_Sold` (`NULL`)
  - `TXN044`: Missing `Product_Name` (`NULL`)
  - `TXN045`: Invalid zero `Unit_Price` (`0`)
- **Clean Records Retained:** `45`

### Category-Wise Revenue (Task 3.4)
| Category | Transactions | Total Units Sold | Total Revenue (₹) |
| :--- | :---: | :---: | :---: |
| Electronics | 12 | 34 | 612,200 |
| Appliances | 8 | 17 | 332,300 |
| Furniture | 8 | 23 | 323,100 |
| Accessories | 10 | 121 | 170,750 |
| Stationery | 7 | 144 | 49,600 |

### Top 5 Best-Selling Products (Task 3.5)
- **By Revenue:**
  1. Apple iPad Air (`Electronics`) — ₹174,000 (3 units)
  2. Dell Inspiron Laptop (`Electronics`) — ₹162,000 (3 units)
  3. Samsung 27-inch Monitor (`Electronics`) — ₹129,500 (7 units)
  4. Bosch Dish Washer (`Appliances`) — ₹126,000 (3 units)
  5. Ergonomic Office Chair (`Furniture`) — ₹112,500 (9 units)
- **By Quantity Sold:**
  1. Gel Pen Pack (12 pcs) — 70 units
  2. A4 Printing Paper Ream — 65 units
  3. Logitech Wireless Mouse — 51 units
  4. USB-C Multiport Hub — 36 units
  5. Mechanical Keyboard — 18 units

### Location-Wise Revenue (Task 3.6)
| Store Location | Transactions | Total Units | Total Revenue (₹) | Avg Order Value (₹) |
| :--- | :---: | :---: | :---: | :---: |
| Bengaluru | 10 | 82 | 479,300 | 47,930.00 |
| Mumbai | 8 | 60 | 315,410 | 39,426.25 |
| Delhi | 8 | 65 | 236,400 | 29,550.00 |
| Hyderabad | 7 | 43 | 229,940 | 32,848.57 |
| Chennai | 6 | 58 | 120,400 | 20,066.67 |
| Pune | 6 | 31 | 106,500 | 17,750.00 |

### High-Value Transactions (`Total_Sales > ₹10,000`) (Task 3.7)
- **Count:** `36` out of `45` clean transactions exceeded ₹10,000, led by `TXN011` (Apple iPad Air, Mumbai, ₹116,000) and `TXN001` (Dell Inspiron Laptop, Bengaluru, ₹108,000).

---

## Task 5: Comparison of RDDs and DataFrames

| Dimension | Spark RDD | Spark DataFrame |
| :--- | :--- | :--- |
| **Data Representation** | Distributed collection of untyped/JVM or pickled Python objects (`Row` / tuples) | Distributed collection of named columns with a known **Schema** (`StructType`) |
| **Memory Management** | Standard JVM heap / Python object serialization (higher GC overhead) | **Project Tungsten** off-heap binary `InternalRow` format (compact, cache-friendly) |
| **Query Optimization** | None — executes user lambdas verbatim in the order written | **Catalyst Optimizer** rewrites logical plans (predicate pushdown, column pruning, constant folding) |
| **Code Execution** | Interpreted lambda / Python UDF serialization across JVM–Python pipe | **Whole-Stage Code Generation** compiles query operators into fused Java bytecode in JVM |
| **Type & Schema Errors** | Caught at runtime | Schema/column errors caught at analysis time before execution |
| **Observed Runtime (Same Query)** | **`0.9363 s`** (PySpark RDD `map` -> `reduceByKey` -> `sortBy`) | **`0.3631 s`** (DataFrame `withColumn` -> `groupBy` -> `agg` -> `orderBy`, **~2.58x faster**) |

---

## Task 6 & 7: Spark UI, Lazy Evaluation, and Catalyst Optimization

### Lazy Evaluation Proof
In `sales_analysis.py`, chaining `withColumn`, `filter`, `groupBy`, `agg`, and `orderBy` kept the active job count unchanged (`32` jobs before -> `32` jobs after transformation definition). Only upon invoking `.show()` did Spark compile and execute the plan (`34` jobs).

### How Catalyst Optimizes DataFrame Queries
From `.explain(extended=True)` in `outputs/assignment2_output.txt`:
1. **Unresolved -> Analyzed Logical Plan:** Resolves column names (`Store_Location`, `Quantity_Sold`, `Unit_Price`) and data types against the catalog schema.
2. **Optimized Logical Plan:**
   - **Column Pruning:** Notice `Project [Store_Location#20, Total_Sales#2363]` drops all unused columns (`Transaction_ID`, `Product_Name`, `Category`, `Transaction_Date`) before the `Aggregate`.
   - **Predicate Pushdown & Null Injection:** `Filter (isnotnull(Total_Sales#2363) AND (Total_Sales#2363 > 10000))` is pushed directly above the scan (`InMemoryTableScan` / `FileScan csv`) before any shuffle or aggregation.
3. **Physical Plan & Whole-Stage Codegen:**
   - Uses two-phase **partial + final `HashAggregate`** (map-side partial aggregation before `Exchange hashpartitioning(Store_Location#20, 4)`) to minimize shuffle traffic, followed by `Exchange rangepartitioning` and `Sort` under `AdaptiveSparkPlan`.

### Spark UI & DAG Screenshots
- [Spark UI Jobs Overview](screenshots/a2_spark_ui_jobs.png)
- [Job DAG Visualization](screenshots/a2_job_dag.png)
- [Spark UI Stages](screenshots/a2_spark_ui_stages.png)
- [Spark SQL / DataFrame Queries](screenshots/a2_spark_ui_sql.png)
- [Catalyst SQL Execution DAG](screenshots/a2_sql_execution_dag.png)

