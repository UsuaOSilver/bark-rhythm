"""Round 2: gaps alone against chance, on dogs the model has never heard.

Usage: python src/round2.py <marks.csv> <clips.csv from round 1> <output folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from model import (SITUATIONS, by_dog, gap_features, gap_table, hold_out_dogs, interval,
                   recordings, shuffled)

SHUFFLES = 5000


def test(name, X, y, dog, classes):
    n = len(classes)
    score = lambda labels: np.mean(list(by_dog(labels, hold_out_dogs(X, labels, dog, n), dog).values()))
    pred = hold_out_dogs(X, y, dog, n)
    dogs = by_dog(y, pred, dog)
    mean, lo, hi = interval(list(dogs.values()))
    null = shuffled(score, y, dog, SHUFFLES)
    p = (1 + (null >= mean - 1e-12).sum()) / (1 + SHUFFLES)
    print(f"\n{name}: mean {mean:.3f} (95% interval over dogs {lo:.3f} to {hi:.3f}), chance {1/n:.3f}, "
          f"shuffled labels {null.mean():.3f}, p = {p:.4f}, dogs above chance {sum(v > 1/n for v in dogs.values())} of {len(dogs)}")
    hits = {classes[k]: round(float((pred[y == k] == k).mean()), 3) for k in range(n)}
    print("  hit rate by situation, all dogs pooled:", hits)
    print("  by dog:", {d: round(float(v), 3) for d, v in dogs.items()})
    print("  rows = true, columns = guessed\n", pd.crosstab(pd.Categorical.from_codes(y, classes), pd.Categorical.from_codes(pred, classes), dropna=False).to_string())
    return dogs, dict(test=name, mean=mean, low=lo, high=hi, chance=1 / n, shuffled=null.mean(), p=p)


def main(marks_csv, clips_csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gaps = gap_table(pd.read_csv(marks_csv))
    rec = recordings(gaps, gap_features)
    print("recordings with 2 or more gaps\n", pd.crosstab(rec.dog, rec.situation).to_string())
    print("\ntypical gap in seconds, median over recordings\n",
          (10 ** rec.groupby("situation").typical.median()).round(3).to_string())
    y, dog = rec.situation.map(SITUATIONS.index).to_numpy(), rec.dog.to_numpy()
    X = rec[["typical", "spread"]].to_numpy()
    main_dogs, a = test("gaps alone", X, y, dog, SITUATIONS)

    # simple baseline: always say the commonest situation in the training dogs
    common = np.empty(len(y), int)
    for d in np.unique(dog):
        common[dog == d] = np.bincount(y[dog != d]).argmax()
    base = by_dog(y, common, dog)
    print("\nalways the commonest situation: mean", round(np.mean(list(base.values())), 3))

    # warning baseline: how the editor cut the clips, no gaps
    clips = pd.read_csv(clips_csv)
    cut = clips.groupby(["dog", "situation", "recording"]).agg(
        n_clips=("seconds", "size"), seconds=("seconds", "sum"), one=("barks", lambda b: (b == 1).mean())).reset_index()
    cut = rec.merge(cut, on=["dog", "situation", "recording"], how="left")
    Z = np.column_stack([np.log(cut.n_clips), np.log(cut.seconds), cut.one])
    cut_dogs, b = test("cutting only (warning)", Z, y, dog, SITUATIONS)

    # play against disturbance, the pair the paper's average gap could not split
    two = rec.situation != "isolation"
    pair = ["disturbance", "play"]
    pair_dogs, c = test("play or disturbance", X[two], rec.situation[two].map(pair.index).to_numpy(), dog[two], pair)

    pd.DataFrame([a, b, c]).round(4).to_csv(out / "summary.csv", index=False)
    pd.DataFrame({"gaps_alone": main_dogs, "commonest": base, "cutting_only": cut_dogs,
                  "play_or_disturbance": pair_dogs}).round(4).rename_axis("dog").to_csv(out / "by_dog.csv")


if __name__ == "__main__":
    main(*sys.argv[1:4])
