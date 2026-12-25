from pathlib import Path
import kagglehub

handle = "meruvulikith/190k-spam-ham-email-dataset-for-classification"
path = Path(kagglehub.dataset_download(handle))
print(path)
for file in path.rglob("*.csv"):
    print(file.name, file.stat().st_size, "bytes")
