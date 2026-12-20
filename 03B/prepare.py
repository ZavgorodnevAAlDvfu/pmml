from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import yaml

archive = Path("graz.zip")
if not archive.exists():
    urlretrieve("https://www.kaggle.com/api/v1/datasets/download/jasonroggy/grazpedwri-dx", archive)

root = Path("wrist")
with ZipFile(archive) as source:
    data = pd.read_csv(source.open("dataset.csv"))
    names = yaml.safe_load(source.read("folder_structure/yolov5/meta.yaml"))["names"]
    names.remove("foreignbody")
    paths = {Path(p).stem: p for p in source.namelist() if p.endswith(".png")}

patients = np.random.default_rng(42).permutation(data.patient_id.unique())
train_ids, val_ids, test_ids = np.split(patients, [int(len(patients) * 0.8), int(len(patients) * 0.9)])
data["split"] = "train"
data.loc[data.patient_id.isin(val_ids), "split"] = "val"
data.loc[data.patient_id.isin(test_ids), "split"] = "test"

for split in ["train", "val", "test"]:
    for folder in ["images", "labels"]:
        (root / folder / split).mkdir(parents=True, exist_ok=True)


def prepare(row):
    stem, split, raw, labels = row
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = image.shape
    scale = 512 / max(h, w)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(root / "images" / split / f"{stem}.png"), resized)

    filtered = []
    for line in labels.decode().splitlines():
        label, coords = line.split(maxsplit=1)
        if int(label) != 2:
            index = int(label) if int(label) < 2 else int(label) - 1
            filtered.append(f"{index} {coords}")
    (root / "labels" / split / f"{stem}.txt").write_text("\n".join(filtered))


cv2.setNumThreads(1)
with ZipFile(archive) as source, ThreadPoolExecutor(12) as pool:
    rows = data[["filestem", "split"]].itertuples(index=False, name=None)
    batch = []
    for stem, split in rows:
        labels = source.read(f"folder_structure/yolov5/labels/{stem}.txt")
        batch.append((stem, split, source.read(paths[stem]), labels))
        if len(batch) == 128:
            list(pool.map(prepare, batch))
            batch.clear()
    list(pool.map(prepare, batch))

data[["filestem", "patient_id", "split"]].to_csv(root / "split.csv", index=False)
config = {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
          "test": "images/test", "names": names}
Path("wrist.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
