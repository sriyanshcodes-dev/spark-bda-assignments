# Assignment 1: Student Academic Performance Analysis Using Apache Spark RDDs

## Overview
This Scala application models university student academic records and analyzes them using Apache Spark Resilient Distributed Datasets (RDDs). It demonstrates entity modeling, core RDD transformations and actions, lazy evaluation, lineage DAG inspection, and distributed partition execution.

## Project Structure
- `src/main/scala/StudentPerformanceApp.scala` — Main Spark RDD application (`Student` case class + all tasks 1–7).
- `build.sbt` — Standard sbt project configuration (Scala `2.13.15`, Spark Core `3.5.3`).
- `outputs/assignment1_output.txt` — Full console output captured from running the application.
- `screenshots/` — Spark Web UI screenshots (Jobs, Stages, and DAG Visualization).

## How to Run

### Option 1: Using `scala-cli` (Recommended)
```bash
scala-cli run assignment1_rdd/src/main/scala/StudentPerformanceApp.scala
```
To keep the Spark Web UI (`http://localhost:4040`) alive for 30 seconds after execution:
```bash
scala-cli run assignment1_rdd/src/main/scala/StudentPerformanceApp.scala -- --keep-ui=30
```

### Option 2: Using `sbt`
```bash
cd assignment1_rdd
sbt run
```

---

## Implemented Tasks & Results

### Tasks 1–3: `Student` Entity & RDD Operations
- **Entity Class:** `case class Student(studentId: String, name: String, department: String, semester: Int, marks: Double)`
- **Dataset:** 15 `Student` records across 5 departments (`CSE`, `ECE`, `MECH`, `IT`, `CIVIL`), parallelized into `studentRDD` with **4 partitions**.
- **Students Scoring > 75 Marks:** 9 students (`S108` Sneha Kulkarni `95.50` down to `S102` Diya Nair `76.00`).
- **Students per Department:**
  - `CSE`: 4, `ECE`: 3, `IT`: 3, `MECH`: 3, `CIVIL`: 2
- **Overall Average Marks:** `79.07` (Total Marks: `1186.00` across `15` students).
  - Department averages: `IT` `85.83`, `CSE` `84.75`, `MECH` `76.83`, `CIVIL` `76.00`, `ECE` `69.00`.
- **Highest Scorer:** `S108` — Sneha Kulkarni (`CSE`, Sem 7, `95.50` marks).

### Task 4: Transformations vs. Actions
| Aspect | RDD Transformations (`map`, `filter`, `reduceByKey`) | RDD Actions (`collect`, `count`, `reduce`, `take`) |
| :--- | :--- | :--- |
| **Return Type** | Returns a new `RDD[T]` | Returns a concrete value to the Driver or writes to storage |
| **Evaluation** | **Lazy** — records lineage only | **Eager** — triggers DAG scheduling and task execution |
| **Spark Jobs Triggered** | `0` (verified via `statusTracker`: stayed at `9` jobs after `filter` + `map`) | Triggers 1 or more Spark Jobs (`9` -> `10` jobs on `count()`) |

### Task 5: Observing Spark's Lazy Evaluation Behaviour
A three-stage transformation pipeline (`filter(marks >= 80)` -> `map` -> `map`) containing trace `println` statements was constructed without invoking an action:
- **During pipeline definition:** `0` trace lines were printed because Spark only built the RDD lineage graph (`LazyEvaluationPipelineRDD`).
- **Upon calling `.collect()`:** All 4 partitions executed pipelined element-by-element (`filter -> map1 -> map2` fused per record inside each task), returning the 7 distinction records (`marks >= 80.0`).

---

## Task 6: Examining the Spark DAG

Below is the actual physical RDD lineage captured from `toDebugString`:

```text
[DAG 1] Narrow + Wide Transformation DAG (deptCountsRDD):
(4) DepartmentCountsRDD ShuffledRDD[11] at sortByKey at StudentPerformanceApp.scala:98 []
 +-(4) ShuffledRDD[8] at reduceByKey at StudentPerformanceApp.scala:97 []
    +-(4) MapPartitionsRDD[7] at map at StudentPerformanceApp.scala:96 []
       |  StudentRecordsRDD ParallelCollectionRDD[0] at parallelize at StudentPerformanceApp.scala:76 []

[DAG 2] Multi-stage Filter + Sort DAG (highScorersRDD):
(4) HighScorersRDD MapPartitionsRDD[6] at sortBy at StudentPerformanceApp.scala:90 []
 |  ShuffledRDD[5] at sortBy at StudentPerformanceApp.scala:90 []
 +-(4) MapPartitionsRDD[2] at sortBy at StudentPerformanceApp.scala:90 []
    |  MapPartitionsRDD[1] at filter at StudentPerformanceApp.scala:89 []
    |  StudentRecordsRDD ParallelCollectionRDD[0] at parallelize at StudentPerformanceApp.scala:76 []

[DAG 3] Chained Narrow Transformation DAG (lazyPipelineRDD):
(4) LazyEvaluationPipelineRDD MapPartitionsRDD[23] at map at StudentPerformanceApp.scala:171 []
 |  MapPartitionsRDD[22] at map at StudentPerformanceApp.scala:167 []
 |  MapPartitionsRDD[21] at filter at StudentPerformanceApp.scala:163 []
 |  StudentRecordsRDD ParallelCollectionRDD[0] at parallelize at StudentPerformanceApp.scala:76 []
```

### Key Observations
- **Narrow Dependencies (`|`)**: `ParallelCollectionRDD -> MapPartitionsRDD` (`filter`, `map`) keep each child partition dependent on at most one parent partition. Spark pipelines consecutive narrow transformations into a single stage without network I/O (`DAG 3` runs in 1 stage).
- **Wide Dependencies / Shuffle Boundaries (`+-`)**: `reduceByKey`, `sortByKey`, and `sortBy` introduce `ShuffledRDD` boundaries where data must be partitioned by key across executors. The `DAGScheduler` splits execution into separate stages (`ShuffleMapStage` followed by `ResultStage`).

### Spark UI & DAG Screenshots
- [Spark UI Jobs Overview](screenshots/a1_spark_ui_jobs.png)
- [Job DAG Visualization](screenshots/a1_job_dag.png)
- [Spark UI Stages](screenshots/a1_spark_ui_stages.png)

---

## Task 7: How Spark Distributes Processing Tasks Across the Cluster

1. **Driver & SparkContext:** The Driver hosts `SparkContext`, builds the logical RDD lineage graph, and coordinates execution.
2. **Partitioning Data:** `sc.parallelize(students, 4)` splits the 15 records into 4 logical partitions:
   - Partition 0: `[S101, S102, S103]` (3 records)
   - Partition 1: `[S104, S105, S106, S107]` (4 records)
   - Partition 2: `[S108, S109, S110, S111]` (4 records)
   - Partition 3: `[S112, S113, S114, S115]` (4 records)
3. **DAGScheduler (Stages):** When an action (e.g., `collect()`, `reduce()`) is invoked, the `DAGScheduler` traverses the RDD lineage backward from the target RDD, breaking the graph at every wide dependency (`ShuffledRDD`) into a DAG of **Stages**.
4. **TaskScheduler & Cluster Manager:** Each Stage creates one **Task per partition** (4 tasks per stage here). The `TaskScheduler` requests executor resources from the Cluster Manager (Standalone, YARN, Kubernetes, or `local[*]`) and assigns tasks using **data locality** (`PROCESS_LOCAL` > `NODE_LOCAL` > `RACK_LOCAL` > `ANY`) so computation moves to where data resides.
5. **Executor Execution & Shuffle:** Executors run tasks in parallel threads across CPU cores. In `reduceByKey`, Spark performs map-side combining locally within each partition before writing shuffle blocks, minimizing network transfer during the wide shuffle.
6. **Fault Tolerance via Lineage:** If any partition or executor fails mid-stage, Spark uses the immutable RDD lineage (`toDebugString`) to recompute only the lost partition rather than restarting the entire job.

