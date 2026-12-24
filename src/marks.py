"""Read the bark marks that the study's authors placed by hand (cue points in the filtered copies).

Usage: python src/marks.py <clips.csv from round 1> <folder with the marked wav files> <output csv>

The raw archive has no licence, so neither its audio nor the table of bark times is in this repo.
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LETTER = {"isolation": "c", "play": "p", "disturbance": "a"}


def read_marks(path):
    """Return (start, end) in seconds for each mark, and the clip length."""
    b = Path(path).read_bytes()
    pos, start, length, rate, block, size = 12, {}, {}, None, None, None
    while pos + 8 <= len(b):
        name, n = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        x = b[pos + 8:pos + 8 + n]
        pos += 8 + n + (n & 1)
        if name == b"fmt ":
            rate, block = struct.unpack("<I", x[4:8])[0], struct.unpack("<H", x[12:14])[0]
        elif name == b"data":
            size = n
        elif name == b"cue ":
            for j in range(struct.unpack("<I", x[:4])[0]):
                cue = struct.unpack("<II4sIII", x[4 + 24 * j:28 + 24 * j])
                start[cue[0]] = cue[5]
        elif name == b"LIST" and x[:4] == b"adtl":
            q = 4
            while q + 8 <= len(x):
                kind, m = x[q:q + 4], struct.unpack("<I", x[q + 4:q + 8])[0]
                if kind == b"ltxt":
                    i, samples = struct.unpack("<II", x[q + 8:q + 16])
                    length[i] = samples
                q += 8 + m + (m & 1)
    marks = sorted((s / rate, (s + length.get(i, 0)) / rate) for i, s in start.items())
    return np.array(marks).reshape(-1, 2), size / block / rate


def take(name):
    m = re.search(r"[-.]?([ACP])[-.]\d*[-.]?(\d+)[-.]?([A-Za-z]?)(?=[.(_]|$)", name, flags=re.I)
    return (m.group(2) + m.group(3)).lower() if m else ""


def main(clips_csv, folder, out):
    clips = pd.read_csv(clips_csv)
    files = []
    for p in sorted(Path(folder).rglob("*.wav")):
        marks, seconds = read_marks(p)
        m = re.search(r"^[A-Za-z]+[.\-\d]*?([ACP])[.\-\d]", p.name, flags=re.I)
        files.append(dict(dog=p.name.lower()[:2], letter=m.group(1).lower() if m else "?",
                          take=take(p.name), seconds=seconds, marks=marks, name=p.name))
    rows, lost = [], []
    for c in clips.itertuples():
        same = [f for f in files if f["dog"] == c.dog.lower()[:2] and f["letter"] == LETTER[c.situation]
                and abs(f["seconds"] - c.seconds) < 0.002 and len(f["marks"])]
        # two takes of the same length: keep the one with the same take name
        if len({f["name"] for f in same}) > 1:
            same = [f for f in same if f["take"] == take(getattr(c, "clip"))]
        if not same:
            lost.append(getattr(c, "clip"))
            continue
        for s, e in same[0]["marks"]:
            rows.append(dict(dog=c.dog, situation=c.situation, recording=c.recording,
                             clip=getattr(c, "clip"), start=s, end=e))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(clips) - len(lost)} of {len(clips)} clips have the authors' marks, {len(rows)} barks")
    print("no marks:", lost)


if __name__ == "__main__":
    main(*sys.argv[1:4])
