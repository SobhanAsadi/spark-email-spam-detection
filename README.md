# Scalable Email Spam Detection with Apache Spark

This study compares two PySpark MLlib spam filters and measures how quickly one computer can turn email text into feature vectors. Both filters use the same test messages. A separate strong-scaling benchmark varies the number of local Spark threads while holding the input fixed.

- **Classification.** TF-IDF with logistic regression achieved **96.44% accuracy** and **96.18% spam F1**. It flagged 128 fewer legitimate messages and missed 499 fewer spam messages than the count-based Naive Bayes pipeline.
- **Feature extraction.** Moving from one to eight local threads gave a **4.405× speedup** and a **77.30% runtime reduction**. Each full pass processed **49,234,400 tokens**. These measurements exclude training and inference.

[Final report (PDF)](docs/Final_Report.pdf) · [Research proposal (PDF)](docs/Proposal.pdf) · [Presentation (PPTX)](docs/Presentation.pptx)

## Dataset and preprocessing

The [Kaggle spam and ham email dataset](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification) contains **193,852 original emails**. The local CSV was 357,681,979 bytes with columns named `label` and `text`. Ham means legitimate mail. The repository contains aggregate statistics and checksums only. Obtain the data separately under the source terms.

| Population | Ham | Spam | Total |
|---|---:|---:|---:|
| Original | 102,160 | 91,692 | 193,852 |
| Clean | 101,725 | 90,387 | 192,112 |
| Train | 81,376 | 72,318 | 153,694 |
| Test | 20,349 | 18,069 | 38,418 |

An independent [CSV audit](audit.py) counted 28,906 multiline messages. Spark read quoted line breaks, lowercased the text, collapsed whitespace and trimmed both ends. Removing two blank records and collapsing 1,733 extra copies by SHA-256 digest left 192,117 distinct texts. Five groups contained conflicting labels. Excluding them left **192,112 unique cleaned emails**.

Spark assigns a message to the test set when `pmod(xxhash64(id, 42), 5) = 0`. The pipeline checks identifier uniqueness, disjoint splits and the presence of both classes in both sets. The 16 Parquet output files occupied 189,440,417 bytes. Spark planned 17 input partitions for every benchmark configuration. File count and scan task count can differ because Spark plans file ranges at read time.

## Architecture

```mermaid
flowchart TD
    A["Kaggle CSV"] --> B["Spark DataFrame with multiline parsing"]
    B --> C["Normalize, group by digest and remove conflicts"]
    C --> D["Parquet with deterministic split flag"]
    D --> E["RegexTokenizer"]
    E --> F["HashingTF with 32,768 bins"]
    F --> G["Term counts"]
    G --> H["Multinomial Naive Bayes"]
    F --> I["TF-IDF with training-only IDF"]
    I --> J["Regularized logistic regression"]
    H --> K["Shared test set"]
    J --> K
    F --> L["Separate benchmark on the entire corpus"]
    L --> M["Sum feature vectors and count emails"]
```

## Classification

RegexTokenizer extracts sequences of Unicode letters and digits at least two characters long. HashingTF maps occurrences into 32,768 bins. Multinomial Naive Bayes (NB) uses the counts directly. Logistic regression (LR) uses TF-IDF with IDF fitted on training messages only, L2 regularization of 0.05 and at most 15 iterations. Both feature weighting and classifier changed, so the comparison applies to complete pipelines.

### Holdout results

Spam is the positive class. Accuracy covers all messages. Precision, recall and F1 refer to spam. The false-positive rate (FPR) uses the 20,349 legitimate emails as its denominator.

| Pipeline | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Counts + NB | 94.81% | 96.44% | 92.37% | 94.36% | 3.03% |
| TF-IDF + LR | 96.44% | 97.24% | 95.14% | 96.18% | 2.40% |

### Confusion matrices

Rows give the true class. The prediction columns count emails.

| Pipeline | Actual | Predicted ham | Predicted spam |
|---|---|---:|---:|
| Counts + NB | Ham | 19,733 | 616 |
| Counts + NB | Spam | 1,378 | 16,691 |
| TF-IDF + LR | Ham | 19,861 | 488 |
| TF-IDF + LR | Spam | 879 | 17,190 |

False alarms fell from 30.27 to 23.98 per 1,000 legitimate emails. See the [classification metrics](metrics.json), [split counts](split.json) and [error comparison](figures/07_errors.png).

## Parallel text processing on one machine

The benchmark ran on Windows 10 Enterprise with an Intel Core i7-12650H (10 physical cores, 16 logical processors), about 16 GB of RAM, Python 3.12.10, Java 17.0.15 and PySpark 3.5.5. Driver memory was 3 GB and adaptive query execution was off. The initial comparison of one and four threads expanded to four configurations.

Each configuration used a separate local Spark process. Seed 42 selected the order 1, 8, 2, 4. Each process ran one excluded warm-up and three timed repetitions without explicit DataFrame caching. Spark startup, Java compilation and dataset fingerprinting occurred before timing.

Spark evaluates transformations lazily. Each timed action scanned Parquet, tokenized text, hashed terms and collected a vector sum and row count. A count alone could let Spark skip feature extraction. All 16 passes returned 192,112 emails and 49,234,400 token occurrences. The [physical plan](results/spark_evidence/plan8.txt) and [stage counters](results/spark_evidence/stages8.json) show the scan, partial aggregation and final exchange.

| Threads | Median (s) | Emails/s | Speedup | Efficiency | CV |
|---:|---:|---:|---:|---:|---:|
| 1 | 30.245 | 6,352 | 1.000× | 100.00% | 0.77% |
| 2 | 15.759 | 12,191 | 1.919× | 95.96% | 1.66% |
| 4 | 9.684 | 19,837 | 3.123× | 78.08% | 1.58% |
| 8 | 6.865 | 27,983 | 4.405× | 55.07% | 1.14% |

![Median runtime and all three observations per thread count](figures/08_median_s.png)

![Measured speedup against ideal linear scaling](figures/10_speedup.png)

Throughput divides 192,112 by median seconds. Speedup divides the one-thread median by each median. Efficiency divides speedup by thread count and expresses the result as a percentage. CV is sample standard deviation divided by mean runtime, expressed as a percentage.

Eight threads finished fastest. Doubling from four to eight saved another 2.819 seconds while efficiency fell from 78.08% to 55.07%. The final aggregation uses one partition. Uneven task completion, scheduling overhead and memory contention may contribute to the gap from linear speedup. Efficiency does not measure CPU utilization.

[Raw timings and summary (CSV)](results/benchmark_summary.csv) · [Summary (JSON)](results/benchmark_summary.json) · [System settings](results/system_info.json) · [Efficiency plot](figures/11_efficiency_pct.png)

## Repository structure

| Location | Purpose |
|---|---|
| [run.py](run.py), [audit.py](audit.py), [download.py](download.py) | Preparation, classifiers, independent audit and optional Kaggle download |
| [benchmark.py](benchmark.py), [check.py](check.py) | Sequential benchmark suite and verification |
| [windows_spark.py](windows_spark.py), [WindowsLocalFS.java](WindowsLocalFS.java) | Process-local Windows configuration and Hadoop filesystem adapter |
| [requirements.txt](requirements.txt) | Spark environment dependencies |
| [audit.json](audit.json), [split.json](split.json), [metrics.json](metrics.json) | Corpus and model results |
| [1 thread](bench1.json), [2 threads](bench2.json), [4 threads](bench4.json), [8 threads](bench8.json) | Warm-ups, measured runs and job identifiers |
| [results](results/) | Summaries, input fingerprints, execution plans and stage counters |
| [figures](figures/), [scripts](scripts/) | 300 DPI PNGs, editable SVGs and plotting code |
| [docs](docs/) | Proposal, report and slides |

## Installation and reproduction

Use a fresh working copy for experiments. Preparation replaces `data/clean`, and the commands below regenerate local result files. Run from the repository root in PowerShell 7 on Windows. The suite uses Windows hardware queries and process checks. Install Python 3.12 and a JDK 17 with both `java` and `javac`.

```powershell
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
```

### Windows and Java 17

Point `JAVA_HOME` at the JDK 17 installation directory in the current shell. If another JDK is the default, replace the first line with the path to your JDK 17 folder. The explicit project override takes priority over automatic Temurin discovery.

```powershell
$env:SPAM_JDK17 = $env:JAVA_HOME
& "$env:SPAM_JDK17\bin\java.exe" -version
& "$env:SPAM_JDK17\bin\javac.exe" -version
& $py run.py fixture
```

The Windows helper sets Spark and Python paths for the child process and binds local Spark to loopback. It compiles the Java adapter under `artifacts/windows-classes`. The adapter uses Java directory listing and inherited Windows ACLs, leaving POSIX chmod unimplemented. This local setup can emit native Hadoop warnings. The fixture checks handling of multiline text, duplicates, blank text and conflicting labels without using real email.

### Obtain the dataset

Download the [Kaggle archive](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification) and extract `spam_Emails_data.csv` into `data/`. Alternatively, run `& $py download.py` and copy the CSV from the printed KaggleHub cache path to that location. Keep any Kaggle authentication files outside the repository. The audit expects the exact column order `label,text` and labels `Ham` and `Spam`.

### Reproduce the study

```powershell
& $py audit.py data/spam_Emails_data.csv > audit.json
& $py run.py prepare data/spam_Emails_data.csv
& $py run.py train
& $py benchmark.py
& $py check.py
```

Allow the suite to finish before validating. Avoid concurrent training or benchmarks. A single diagnostic run such as `& $py run.py bench 4` replaces its raw JSON but does not refresh the whole summary. The full suite backs up existing benchmark outputs under `artifacts/` and writes a new [integrity manifest](results/integrity.json). The validator compares the exact local CSV, Parquet files and result hashes against that manifest. A fresh clone lacks those private inputs. Regenerating Parquet can change file names and checksums, so validate against the manifest from the same run.

### Figures and document dependencies

Rebuild the 13 figure pairs from the committed results without the email dataset. Use a separate Python 3.12 environment because plotting uses a different NumPy version.

```powershell
python -m venv .venv-figures
$fig = ".\.venv-figures\Scripts\python.exe"
& $fig -m pip install -r scripts/requirements-figures.txt
& $fig scripts/generate_figures.py
```

The academic files are finished deliverables. Their separate authoring environment used python-docx, lxml, openpyxl, Pillow, pypdf, pypdfium2, Node.js and the OpenAI presentation runtime. Microsoft Word and PowerPoint rendered the documents and slides. Those authoring tools and private preparation scripts are outside the Spark and plotting workflows.

## Limitations

This moderate corpus and one deterministic split cannot establish future performance on evolving spam campaigns. Exact text matching may miss near-duplicates. Hash collisions can merge unrelated terms. The benchmark measures strong scaling on a single computer. Three timed repetitions per setting describe short-term variation. Operating system caching may affect timings, and CPU temperatures were not measured. The results do not establish multi-node scaling or model serving latency.

## References

- [Apache Spark 3.5.5 feature extraction and TF-IDF](https://spark.apache.org/docs/3.5.5/ml-features.html)
- [Spark classification and regression](https://spark.apache.org/docs/3.5.5/ml-classification-regression.html)
- [Spark transformations, actions and shuffles](https://spark.apache.org/docs/3.5.5/rdd-programming-guide.html)
- [Zaharia et al., Spark: Cluster Computing with Working Sets, 2010](https://www.usenix.org/conference/hotcloud-10/spark-cluster-computing-working-sets)
- [Sakkis et al., Stacking Classifiers for Anti-Spam Filtering of E-Mail, 2001](https://aclanthology.org/W01-0506/)

## Author

[Sobhan Asadi](https://github.com/SobhanAsadi)
