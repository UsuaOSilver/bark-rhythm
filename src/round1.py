"""Round 1: do the labelled clips keep the gaps between barks?

Usage: python src/round1.py <folder with the clips and metadata.csv> <output folder>
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from barks import find_barks

# Set before any real clip was opened (see LOG.md, round 1)
MIN_BARKS = 3      # 3 barks give 2 gaps, the least that can show a rhythm
MIN_CLIPS = 3      # clips with a rhythm needed per dog and situation
MIN_DOGS = 8       # dogs that must pass in at least 2 situations

# Labels in metadata.csv -> situations in Yin and McCowan 2004
SITUATION = {"contact": "isolation", "play": "play", "aggression": "disturbance"}


def recording(file_name):
    """Situation letter and take number: C-1a, C-1b and C-1c all give c1.

    The dog and session parts of the name have typos, so they are not used. Two sessions
    with the same take number are merged, which is the safe direction.
    """
    m = re.search(r"-([ACP])-?(\d+)", file_name, flags=re.I)
    return m.group(1).lower() + m.group(2)


def main(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clips, gaps = [], []
    for row in csv.DictReader(open(data / "metadata.csv")):
        x, sr = sf.read(data / row["file_name"])
        b = find_barks(x, sr)
        key = dict(dog=row["name"], label=row["context"], situation=SITUATION[row["context"]],
                   recording=recording(row["file_name"]), clip=row["file_name"])
        clips.append(dict(key, seconds=len(x) / sr, sample_rate=sr, barks=len(b)))
        gaps += [dict(key, gap_s=g) for g in (b[1:, 0] - b[:-1, 1])]
    clips = pd.DataFrame(clips)
    gaps = pd.DataFrame(gaps, columns=["dog", "label", "situation", "recording", "clip", "gap_s"])
    clips.to_csv(out / "clips.csv", index=False)
    gaps.to_csv(out / "gaps.csv", index=False)

    clips["has_rhythm"] = clips.barks >= MIN_BARKS
    table = clips.groupby(["dog", "situation"]).agg(
        clips=("clip", "size"), recordings=("recording", "nunique"),
        median_seconds=("seconds", "median"), longest_seconds=("seconds", "max"),
        median_barks=("barks", "median"), most_barks=("barks", "max"),
        one_bark=("barks", lambda b: int((b == 1).sum())),
        no_bark=("barks", lambda b: int((b == 0).sum())),
        with_rhythm=("has_rhythm", "sum")).reset_index()
    table.to_csv(out / "by_dog_and_situation.csv", index=False)
    print(table.round(2).to_string(index=False))

    enough = table[table.with_rhythm >= MIN_CLIPS].groupby("dog").size()
    good = sorted(enough[enough >= 2].index)
    print(f"\ndogs that pass: {len(good)} of {clips.dog.nunique()} {good}")
    print("RULE:", "gaps kept" if len(good) >= MIN_DOGS else "gaps not kept, check the raw version")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
