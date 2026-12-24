"""Round 4: does the round 2 result survive a fair cut, and does it hold on other dogs?

Usage: python src/round4.py <marks.csv> <automatic marks of the same clips> <other dogs' marks> <output folder>

Part 1, fair cut: every clip is cut again at the same silence limit, so no editor choice is left.
Part 2, other dogs: train on the 10 dogs, test on clips of other dogs from other people.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from model import (SITUATIONS, by_dog, fit_predict, gap_features, gap_table, hold_out_dogs,
                   interval, recordings, shuffled)
from surprisal import bin_edges, contexts, count, surprisal, tables

MAIN_LIMIT = 0.5               # the silence that ends a bark sequence in the other dogs' data
LIMITS = [0.5, 1.0, 2.0]       # all reported, only 0.5 is the main test
SHUFFLES = 5000
PAIR = ["disturbance", "play"]


def fair_cut(gaps, limit):
    """Drop silences over the limit. What is left on each side becomes its own run of barks."""
    long = gaps.gap > limit
    return gaps.assign(run=long.cumsum())[~long]


def part1(gaps):
    rows, dogs = [], {}
    for limit in LIMITS:
        rec = recordings(fair_cut(gaps, limit), gap_features)
        X, y, dog = rec[["typical", "spread"]].to_numpy(), rec.situation.map(SITUATIONS.index).to_numpy(), rec.dog.to_numpy()
        run = lambda k: by_dog(k, hold_out_dogs(X, k, dog, 3), dog)
        real = run(y)
        m, lo, hi = interval(list(real.values()))
        null = shuffled(lambda k: np.mean(list(run(k).values())), y, dog, SHUFFLES)
        rows.append(dict(limit_s=limit, recordings=len(rec), **rec.situation.value_counts().to_dict(), mean=m, low=lo, high=hi,
                         shuffled=null.mean(), p=(1 + (null >= m - 1e-12).sum()) / (1 + SHUFFLES)))
        dogs[f"limit {limit}"] = real
    return pd.DataFrame(rows).round(4), pd.DataFrame(dogs).round(4)


def balanced(y, pred):
    return np.mean([(pred[y == k] == k).mean() for k in range(2)])


def least_surprised(g_train, y_train, g_new, n_new, of_new):
    """Version B from round 3 for two situations."""
    edges = bin_edges(g_train.log_gap)
    s, c = np.searchsorted(edges, g_train.log_gap), pd.factorize(g_train["clip"] + "|" + g_train["run"].astype(str))[0]
    b1, b2 = contexts(s, c)
    sn, cn = np.searchsorted(edges, g_new.log_gap), pd.factorize(g_new["clip"] + "|" + g_new["run"].astype(str))[0]
    n1, n2 = contexts(sn, cn)
    score = []
    for k in range(2):
        i = y_train == k
        full = surprisal(tables(*count(s[i], b1[i], b2[i])), sn, n1, n2)[1]
        score.append(np.bincount(of_new, full, n_new) / np.bincount(of_new, minlength=n_new))
    return np.array(score).argmin(0)


def part2(auto, other):
    old = fair_cut(gap_table(auto[auto.situation.isin(PAIR)].assign(recording=lambda d: d["clip"])), MAIN_LIMIT)
    new = fair_cut(gap_table(other.assign(recording=lambda d: d["clip"])), MAIN_LIMIT)
    a, b = recordings(old, gap_features), recordings(new, gap_features)
    cols = ["typical", "spread"]
    ya, yb = a.situation.map(PAIR.index).to_numpy(), b.situation.map(PAIR.index).to_numpy()
    Xa, Xb = a[cols].to_numpy(), b[cols].to_numpy()
    home = by_dog(ya, hold_out_dogs(Xa, ya, a.dog.to_numpy(), 2), a.dog.to_numpy())
    print("clips, first 10 dogs:", a.situation.value_counts().to_dict(), " other dogs:", b.situation.value_counts().to_dict())
    print("typical gap, s:", (10 ** a.groupby("situation").typical.median()).round(3).to_dict(), (10 ** b.groupby("situation").typical.median()).round(3).to_dict())
    m, lo, hi = interval(list(home.values()))
    rows = [dict(test="first 10 dogs, held out, same settings", mean=m, low=lo, high=hi)]
    old, new = old[old["clip"].isin(a.recording)], new[new["clip"].isin(b.recording)]
    of = new["clip"].map({c: i for i, c in enumerate(b.recording)}).to_numpy()
    preds = {"other dogs, gaps alone (main)": fit_predict(Xa, ya, Xb, 2),
             "other dogs, least surprised": least_surprised(old, old.situation.map(PAIR.index).to_numpy(), new, len(b), of)}
    rng = np.random.default_rng(0)
    for name, pred in preds.items():
        s = balanced(yb, pred)
        boot = [balanced(yb[i], pred[i]) for i in (rng.integers(0, len(yb), len(yb)) for _ in range(2000))]
        null = np.array([balanced(rng.permutation(yb), pred) for _ in range(SHUFFLES)])
        rows.append(dict(test=name, mean=s, low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975),
                         p=(1 + (null >= s - 1e-12).sum()) / (1 + SHUFFLES),
                         hit_disturbance=(pred[yb == 0] == 0).mean(), hit_play=(pred[yb == 1] == 1).mean()))
    named = b.assign(right=preds["other dogs, gaps alone (main)"] == yb)
    named = named[named.dog.str.startswith("dog_")]
    t = named.groupby(["dog", "situation"]).right.agg(["mean", "size"]).unstack()
    print("named dogs that have both situations\n", t.dropna().round(2).to_string())
    return pd.DataFrame(rows).round(4), pd.DataFrame({"first_dogs": home}).round(4)


def main(marks_csv, auto_csv, other_csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    one, dogs = part1(gap_table(pd.read_csv(marks_csv)))
    print("PART 1\n", one.to_string(index=False), "\n", dogs.round(3).to_string())
    print("\nPART 2")
    two, home = part2(pd.read_csv(auto_csv), pd.read_csv(other_csv))
    print(two.to_string(index=False), "\n", home.round(3).T.to_string())
    one.to_csv(out / "fair_cut.csv", index=False)
    dogs.rename_axis("dog").to_csv(out / "fair_cut_by_dog.csv")
    two.to_csv(out / "other_dogs.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:5])
