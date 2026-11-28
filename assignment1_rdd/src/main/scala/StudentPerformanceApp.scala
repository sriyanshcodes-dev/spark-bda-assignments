//> using scala "2.13.15"
//> using jvm "17"
//> using dep "org.apache.spark::spark-core:3.5.3"
//> using javaOpt "--add-exports=java.base/sun.nio.ch=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.lang=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.io=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.net=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.nio=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.util=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED"
//> using javaOpt "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED"

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD

/** Entity class representing a university student's academic record. */
case class Student(
    studentId: String,
    name: String,
    department: String,
    semester: Int,
    marks: Double
) {
  override def toString: String =
    f"Student(ID=$studentId%-6s, Name=$name%-18s, Dept=$department%-6s, Sem=$semester, Marks=$marks%.2f)"
}

object StudentPerformanceApp {

  def main(args: Array[String]): Unit = {
    val keepUiSeconds = args
      .find(_.startsWith("--keep-ui="))
      .flatMap(arg => arg.stripPrefix("--keep-ui=").toIntOption)
      .getOrElse(0)

    val conf = new SparkConf()
      .setAppName("Assignment 1 - Student Academic Performance Analysis (RDDs)")
      .setMaster("local[*]")
      .set("spark.ui.enabled", "true")

    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")

    try {
      println("=" * 80)
      println("ASSIGNMENT 1: STUDENT ACADEMIC PERFORMANCE ANALYSIS USING APACHE SPARK RDDS")
      println("=" * 80)
      println(s"Spark Version : ${sc.version}")
      println(s"Master        : ${sc.master}")
      println(s"Spark Web UI  : ${sc.uiWebUrl.getOrElse("Unavailable")}")

      // -----------------------------------------------------------------------
      // Task 1 & 2: Create Student objects and convert collection into an RDD
      // -----------------------------------------------------------------------
      val students: Seq[Student] = Seq(
        Student("S101", "Aarav Sharma", "CSE", 5, 88.5),
        Student("S102", "Diya Nair", "ECE", 5, 76.0),
        Student("S103", "Rohan Verma", "CSE", 3, 64.0),
        Student("S104", "Meera Iyer", "MECH", 7, 81.5),
        Student("S105", "Karthik Reddy", "IT", 5, 92.0),
        Student("S106", "Ananya Gupta", "ECE", 3, 72.5),
        Student("S107", "Vikram Joshi", "CIVIL", 7, 68.0),
        Student("S108", "Sneha Kulkarni", "CSE", 7, 95.5),
        Student("S109", "Aditya Menon", "IT", 3, 79.0),
        Student("S110", "Priya Deshmukh", "MECH", 5, 74.0),
        Student("S111", "Siddharth Rao", "CIVIL", 5, 84.0),
        Student("S112", "Neha Patel", "CSE", 3, 91.0),
        Student("S113", "Arjun Krishnan", "ECE", 7, 58.5),
        Student("S114", "Kavya Krishnan", "IT", 7, 86.5),
        Student("S115", "Rahul Bansal", "MECH", 3, 75.0)
      )

      // Parallelize across 4 partitions so partition-level execution is visible in Spark UI
      val studentRDD: RDD[Student] = sc.parallelize(students, numSlices = 4)
      studentRDD.setName("StudentRecordsRDD")

      println(s"\n[Task 2] Created StudentRDD with ${studentRDD.getNumPartitions} partitions.")

      // -----------------------------------------------------------------------
      // Task 3: Perform required RDD operations
      // -----------------------------------------------------------------------
      println("\n--- [Task 3.1] All Student Records ---")
      studentRDD.collect().foreach(println)

      println("\n--- [Task 3.2] Students Scoring More Than 75 Marks ---")
      val highScorersRDD: RDD[Student] = studentRDD
        .filter(_.marks > 75.0)
        .sortBy(_.marks, ascending = false)
      highScorersRDD.setName("HighScorersRDD")
      highScorersRDD.collect().foreach(println)

      println("\n--- [Task 3.3] Total Number of Students in Each Department ---")
      val deptCountsRDD: RDD[(String, Int)] = studentRDD
        .map(s => (s.department, 1))
        .reduceByKey(_ + _)
        .sortByKey()
      deptCountsRDD.setName("DepartmentCountsRDD")
      deptCountsRDD.collect().foreach { case (dept, count) =>
        println(f"  Department: $dept%-6s -> Total Students: $count")
      }

      println("\n--- [Task 3.4] Average Marks of Students ---")
      val (totalMarks, totalStudents) = studentRDD
        .map(s => (s.marks, 1))
        .reduce { case ((m1, c1), (m2, c2)) => (m1 + m2, c1 + c2) }
      val overallAvg = totalMarks / totalStudents
      println(f"  Total Students : $totalStudents")
      println(f"  Total Marks    : $totalMarks%.2f")
      println(f"  Average Marks  : $overallAvg%.2f")

      // Department-wise average marks as additional insight
      val deptAvgRDD: RDD[(String, Double)] = studentRDD
        .map(s => (s.department, (s.marks, 1)))
        .reduceByKey((a: (Double, Int), b: (Double, Int)) => (a._1 + b._1, a._2 + b._2))
        .mapValues(pair => pair._1 / pair._2)
        .sortByKey()
      println("  Department-wise Average Marks:")
      deptAvgRDD.collect().foreach { case (dept, avg) =>
        println(f"    $dept%-6s -> $avg%.2f")
      }

      println("\n--- [Task 3.5] Student with the Highest Marks ---")
      val topStudent: Student = studentRDD.reduce { (s1, s2) =>
        if (s1.marks >= s2.marks) s1 else s2
      }
      println(s"  Top Scorer: $topStudent")

      // -----------------------------------------------------------------------
      // Task 4: Demonstrate difference between RDD Transformations and Actions
      // -----------------------------------------------------------------------
      println("\n--- [Task 4] RDD Transformations vs Actions ---")
      val jobsBeforeTransform = sc.statusTracker.getJobIdsForGroup(null).length
      println(s"  Jobs executed so far: $jobsBeforeTransform")

      // Transformations (Narrow: map, filter; Wide: reduceByKey) -> Return new RDDs, trigger 0 jobs
      val cseTransformedRDD: RDD[(String, Double)] = studentRDD
        .filter(s => s.department == "CSE" || s.department == "IT")
        .map(s => (s.name.toUpperCase, s.marks))
      cseTransformedRDD.setName("CSE_IT_TransformedRDD")

      val jobsAfterTransform = sc.statusTracker.getJobIdsForGroup(null).length
      println(s"  Jobs executed immediately after defining filter() and map() transformations: $jobsAfterTransform")
      println("  -> Transformations only build the lineage graph; no computation occurs yet.")

      // Actions (count, take, collect) -> Return non-RDD result to driver and trigger Spark jobs
      val matchingCount = cseTransformedRDD.count()
      val jobsAfterAction = sc.statusTracker.getJobIdsForGroup(null).length
      println(s"  Action count() returned $matchingCount records (CSE & IT students).")
      println(s"  Jobs executed after calling count() action: $jobsAfterAction")
      println("  Action take(3) results:")
      cseTransformedRDD.take(3).foreach { case (name, marks) =>
        println(f"    $name%-20s : $marks%.2f")
      }

      // -----------------------------------------------------------------------
      // Task 5: Execute multiple transformations and observe lazy evaluation
      // -----------------------------------------------------------------------
      println("\n--- [Task 5] Observing Spark Lazy Evaluation Behaviour ---")
      println("  Step 1: Defining transformation pipeline: filter(marks >= 80) -> map(label) -> map(bonus)")
      val lazyPipelineRDD: RDD[String] = studentRDD
        .filter { s =>
          println(s"    [Lazy Trace - filter] Evaluating ${s.studentId} (${s.marks})")
          s.marks >= 80.0
        }
        .map { s =>
          println(s"    [Lazy Trace - map1]   Formatting ${s.name}")
          (s.department, s.name, s.marks)
        }
        .map { case (dept, name, marks) =>
          println(s"    [Lazy Trace - map2]   Computing distinction status for $name")
          f"$name ($dept) -> $marks%.1f [Distinction]"
        }
      lazyPipelineRDD.setName("LazyEvaluationPipelineRDD")

      println("  Step 2: Transformations defined. Notice ZERO '[Lazy Trace]' lines printed above!")
      println("  Step 3: Now invoking collect() action to trigger evaluation...")
      val distinctionResults = lazyPipelineRDD.collect()
      println(s"  Step 4: collect() finished. Returned ${distinctionResults.length} distinction records:")
      distinctionResults.foreach(r => println(s"    $r"))

      // -----------------------------------------------------------------------
      // Task 6: Examine the DAG generated by Spark
      // -----------------------------------------------------------------------
      println("\n--- [Task 6] Spark RDD Lineage & DAG Inspection (toDebugString) ---")
      println("\n  [DAG 1] Narrow + Wide Transformation DAG (deptCountsRDD):")
      println(deptCountsRDD.toDebugString)

      println("\n  [DAG 2] Multi-stage Filter + Sort DAG (highScorersRDD):")
      println(highScorersRDD.toDebugString)

      println("\n  [DAG 3] Chained Narrow Transformation DAG (lazyPipelineRDD):")
      println(lazyPipelineRDD.toDebugString)

      // Print partition distribution across the 4 partitions
      println("\n--- [Task 7 Preview] Partition Distribution Across Worker Tasks ---")
      val partitionSummary = studentRDD
        .mapPartitionsWithIndex { (partId, iter) =>
          val list = iter.toList
          Iterator((partId, list.size, list.map(_.studentId).mkString(", ")))
        }
        .collect()
      partitionSummary.foreach { case (pid, count, ids) =>
        println(f"  Partition $pid -> $count records [$ids]")
      }

      if (keepUiSeconds > 0) {
        println(s"\n[Spark UI] Keeping SparkContext alive for $keepUiSeconds seconds at ${sc.uiWebUrl.getOrElse("")} ...")
        Thread.sleep(keepUiSeconds * 1000L)
      }
    } finally {
      sc.stop()
    }
  }
}
