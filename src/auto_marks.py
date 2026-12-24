"""Bark times from the automatic counter, for the clips of the first 10 dogs.

Usage: python src/auto_marks.py <clips.csv from round 1> <folder with the clips> <output csv>
"""
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from barks import find_barks

if __name__ == "__main__":
    clips, folder, out = pd.read_csv(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    rows = []
    for c in clips.to_dict("records"):
        x, sr = sf.read(folder / c["clip"])
        rows += [dict(dog=c["dog"], situation=c["situation"], recording=c["recording"], clip=c["clip"], start=s, end=e)
                 for s, e in find_barks(x, sr)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows), "barks")
