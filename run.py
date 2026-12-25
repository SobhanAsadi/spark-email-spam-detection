"""Run from the repository root with Python and JDK 17."""
import json, sys, os
from pathlib import Path
if os.name == "nt":
    from windows_spark import configure
    configure()
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import RegexTokenizer, HashingTF, IDF
from pyspark.ml.classification import NaiveBayes, LogisticRegression

mode = sys.argv[1]
cores = int(sys.argv[2]) if mode == "bench" else 4
spark = (SparkSession.builder.appName("SpamLab-"+mode).master(f"local[{cores}]")
         .config("spark.sql.files.minPartitionNum",16)
         .config("spark.sql.shuffle.partitions",16).config("spark.sql.adaptive.enabled","false")
         .config("spark.driver.memory","3g").config("spark.ui.showConsoleProgress","false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
path = "data/clean"
def save(name, value):
    out = json.dumps(value, indent=2)
    print(out,flush=True)
    Path(name+".json").write_text(out+"\n")

if mode in ("prepare", "fixture"):
    if mode == "fixture":
        import tempfile
        temp = tempfile.TemporaryDirectory()
        source = Path(temp.name)/"sample.csv"
        source.write_text('label,text\nHam,"One,\nTwo"\nHam,"one, TWO"\nSpam,deal\nHam,Both\nSpam,both\nHam,   \n', encoding="utf8")
        path = str(Path(temp.name)/"output")
    else:
        source = Path(sys.argv[2])
    raw = spark.read.csv(str(source), header=True, multiLine=True, escape='"',mode="FAILFAST")
    assert raw.columns == ["label","text"]
    if mode == "prepare":
        audit = json.loads(Path("audit.json").read_text())
        counts = {r.label:r["count"] for r in raw.groupBy("label").count().collect()}
        assert counts == {k:audit["raw"][k] for k in ("Ham","Spam")}
    norm = F.trim(F.regexp_replace(F.lower("text"),r"(?U)\s+"," "))
    df = raw.select(norm.alias("body"), F.when(F.col("label")=="Spam",1.0)
                    .when(F.col("label")=="Ham",0.0).alias("label"))
    clean = (df.where("body <> '' and label is not null").withColumn("id",F.sha2("body",256))
             .groupBy("id").agg(F.first("body").alias("body"),F.min("label").alias("label"),
                                 F.max("label").alias("hi")).where("label = hi").drop("hi")
             .withColumn("test", F.pmod(F.xxhash64("id",F.lit(42)),F.lit(5))==0))
    clean.write.mode("overwrite").parquet(path)
    saved = spark.read.parquet(path)
    if mode == "fixture":
        assert sorted((r.body,r.label) for r in saved.collect()) == [("deal",1),("one, two",0)]
        temp.cleanup()
        print("Fixture passed")
    else:
        ids = saved.select("id","test")
        split = [r.asDict() for r in saved.groupBy("test","label").count().orderBy("test","label").collect()]
        assert {(r["test"],r["label"]) for r in split} == {(t,y) for t in (True,False) for y in (0,1)}
        for y,key in enumerate(["Ham","Spam"]):
            assert sum(r["count"] for r in split if r["label"]==y) == audit["retained"][key]
        assert ids.select("id").distinct().count() == sum(r["count"] for r in split)
        assert not ids.filter("test").join(ids.filter("not test"),"id").take(1)
        assert not saved.where("id is null or body is null or body = '' or sha2(body,256) != id").take(1)
        print("Verified unique IDs, disjoint splits, text digests and class totals")
        save("split",split)
elif mode in ("train","bench"):
    tok = RegexTokenizer(inputCol="body",outputCol="words",pattern=r"[^\p{L}\p{N}]+",minTokenLength=2,toLowercase=False)
    tf = HashingTF(inputCol="words",outputCol="tf",numFeatures=32768)
    if mode == "bench":
        from benchmark import measure
        try:
            measure(spark, cores, tok, tf)
        finally:
            spark.stop()
        sys.exit(0)
    else:
        df = spark.read.parquet(path)
        data = tf.transform(tok.transform(df)).select("test","label","tf").cache()
        train, test = data.where("not test"), data.where("test")
        idf = IDF(inputCol="tf",outputCol="features").fit(train)
        scores = {}
        for name, alg, tr, te in [
            ("NB",NaiveBayes(featuresCol="tf"),train,test),
            ("LR",LogisticRegression(maxIter=15,regParam=0.05),idf.transform(train),idf.transform(test))]:
            pred = alg.fit(tr).transform(te)
            counts = {(r.label,r.prediction):r['count'] for r in pred.groupBy("label","prediction").count().collect()}
            tn,fp,fn,tp = [counts.get(k,0) for k in [(0,0),(0,1),(1,0),(1,1)]]
            scores[name] = dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(tp+fp,1),
                                recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),fpr=fp/max(fp+tn,1))
        save("metrics",scores)
else:
    raise ValueError("Choose prepare, train or bench")
spark.stop()
