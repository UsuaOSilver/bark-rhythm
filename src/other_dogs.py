"""Find barks in the other dogs' clips, and name the dogs where that is possible.

Usage: python src/other_dogs.py <folder with split1.zip, split2.zip, valid_audios.zip and both label files> <output csv>

Clips and labels: huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env (MIT). They have no dog names.
Some are the same files as in huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset, which does name the dog.
The two are matched by SHA-256, read from the public file list, so no DogSpeak audio is downloaded.
"""
import hashlib
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from barks import find_barks

API = "https://huggingface.co/api/datasets/ArlingtonCL2/DogSpeak_Dataset/tree/main/"
SITUATION = {"alerting to sounds": "disturbance", "playing with human": "play",
             "playing with other animals": "play", "playing with toy": "play"}


def tree(path):
    url, out = f"{API}{path}?limit=1000", []
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            out += json.load(r)
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt.group(1) if nxt else None
    return out


def dog_names():
    """SHA-256 of each DogSpeak file -> dog. Files shared by two dogs are left out."""
    found = {}
    for folder in tree("dogspeak_released"):
        dog = re.match(r"dog_\d+", PurePosixPath(folder["path"]).name).group()
        for f in tree(folder["path"]):
            if f.get("lfs"):
                found.setdefault(f["lfs"]["oid"], set()).add(dog)
    return {k: next(iter(v)) for k, v in found.items() if len(v) == 1}


def main(folder, out):
    folder, names, rows = Path(folder), dog_names(), []
    for part, labels, zips in (("train", "train_label.csv", ["split1.zip", "split2.zip"]),
                               ("valid", "valid_labels.csv", ["valid_audios.zip"])):
        table = pd.read_csv(folder / labels)
        label = dict(zip(table["audio_id"], table["activity"].str.lower().str.strip()))
        for z in zips:
            with zipfile.ZipFile(folder / z) as archive:
                for item in archive.infolist():
                    p = PurePosixPath(item.filename)
                    if p.suffix != ".wav" or "__MACOSX" in p.parts or p.name.startswith("._"):
                        continue
                    situation = SITUATION.get(label.get(p.stem))
                    if situation is None:
                        continue
                    data = archive.read(item)
                    x, sr = sf.read(io.BytesIO(data))
                    dog = names.get(hashlib.sha256(data).hexdigest(), "unknown")
                    rows += [dict(dog=dog, situation=situation, clip=f"{part}/{p.stem}", start=s, end=e)
                             for s, e in find_barks(x, sr)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).groupby("situation")["clip"].nunique().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
