"""Use the local JDK and Windows filesystem for this process only."""
import os
import subprocess
import sys
from pathlib import Path


def configure():
    import pyspark
    temurin = Path(os.environ.get("ProgramFiles", "")) / "Eclipse Adoptium"
    jdk = Path(os.environ.get("SPAM_JDK17", temurin / "jdk-17.0.15.6-hotspot"))
    if not jdk.is_dir():
        jdk = Path(os.environ["JAVA_HOME"])
    os.environ.update(JAVA_HOME=str(jdk), PYSPARK_PYTHON="python",
                      PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                      SPARK_HOME=str(Path(pyspark.__file__).parent),
                      SPARK_LOCAL_IP="127.0.0.1")
    classes = Path("artifacts/windows-classes")
    classes.mkdir(parents=True, exist_ok=True)
    jars = Path(pyspark.__file__).parent / "jars"
    subprocess.run([jdk / "bin/javac.exe", "-cp", str(jars / "*"),
                    "-d", classes, "WindowsLocalFS.java"], check=True)
    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        "--driver-class-path artifacts/windows-classes "
        "--conf spark.hadoop.fs.file.impl=WindowsLocalFS pyspark-shell")
