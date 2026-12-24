"""Round 3: does the order of the gaps (surprisal) add anything to the gaps themselves?

Usage: python src/round3.py <marks.csv> <output folder>

Version A (main): round 2 features plus two surprisal numbers per recording.
Version B: one surprisal model per situation, pick the situation that is least surprised.
B0: the same as B but blind to order.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from model import SITUATIONS, by_dog, fit_predict, gap_features, gap_table, hold_out_dogs, interval, recordings
from surprisal import bin_edges, contexts, count, surprisal, tables

SHUFFLES = 1000


class Data:
    def __init__(self, gaps):
        self.rec = recordings(gaps, gap_features)
        key = gaps.dog + "|" + gaps.situation + "|" + gaps.recording
        rkey = self.rec.dog + "|" + self.rec.situation + "|" + self.rec.recording
        g = gaps[key.isin(rkey)].reset_index(drop=True)
        key = g.dog + "|" + g.situation + "|" + g.recording
        self.of = key.map({k: i for i, k in enumerate(rkey)}).to_numpy()       # gap -> recording
        self.clip = pd.factorize(g.dog + "|" + g["clip"])[0]
        self.log_gap = g.log_gap.to_numpy()
        self.y = self.rec.situation.map(SITUATIONS.index).to_numpy()
        self.dog = self.rec.dog.to_numpy()
        self.dogs = np.unique(self.dog)
        self.X = self.rec[["typical", "spread"]].to_numpy()

    def shuffled(self, rng):
        """The same gaps in every clip, in a random order."""
        return self.log_gap[np.lexsort((rng.random(len(self.clip)), self.clip))]


def run(D, log_gap):
    n = len(D.y)
    mean = lambda v, i: np.bincount(D.of[i], v, n) / np.maximum(np.bincount(D.of[i], minlength=n), 1)
    a, b, b0 = np.empty(n, int), np.empty(n, int), np.empty(n, int)
    gap_dog, gap_y = D.dog[D.of], D.y[D.of]
    for held in D.dogs:
        train = gap_dog != held
        sym = np.searchsorted(bin_edges(log_gap[train]), log_gap)
        b1, b2 = contexts(sym, D.clip)
        part = {d: [count(sym[i], b1[i], b2[i]) for k in range(3) for i in [(gap_dog == d) & (gap_y == k)]] for d in D.dogs}
        add = lambda ds, ks: [sum(part[d][k][j] for d in ds for k in ks) for j in range(3)]
        others = [d for d in D.dogs if d != held]
        # A: each recording is scored by a model that never heard its dog
        extra = np.empty((n, 2))
        for d in D.dogs:
            tab = tables(*add([o for o in others if o != d], range(3)))
            i = gap_dog == d
            plain, full = surprisal(tab, sym[i], b1[i], b2[i])
            r = D.dog == d
            extra[r, 0], extra[r, 1] = mean(full, i)[r], mean(plain - full, i)[r]
        X = np.column_stack([D.X, extra])
        new = D.dog == held
        a[new] = fit_predict(X[~new], D.y[~new], X[new], 3)
        # B and B0: least surprised situation
        i = gap_dog == held
        both = [surprisal(tables(*add(others, [k])), sym[i], b1[i], b2[i]) for k in range(3)]
        b0[new] = np.array([mean(s[0], i)[new] for s in both]).argmin(0)
        b[new] = np.array([mean(s[1], i)[new] for s in both]).argmin(0)
    return {"A": by_dog(D.y, a, D.dog), "B": by_dog(D.y, b, D.dog), "B0": by_dog(D.y, b0, D.dog)}


def main(marks_csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    D = Data(gap_table(pd.read_csv(marks_csv)))
    dogs = {"round 2": by_dog(D.y, hold_out_dogs(D.X, D.y, D.dog, 3), D.dog), **run(D, D.log_gap)}
    rng = np.random.default_rng(0)
    null = pd.DataFrame([{k: np.mean(list(v.values())) for k, v in run(D, D.shuffled(rng)).items()} for _ in range(SHUFFLES)])
    rows = []
    for k, v in dogs.items():
        m, lo, hi = interval(list(v.values()))
        p = (1 + (null[k] >= m - 1e-12).sum()) / (1 + SHUFFLES) if k in ("A", "B") else np.nan
        rows.append(dict(version=k, mean=m, low=lo, high=hi, order_shuffled=null[k].mean() if k in null else np.nan, p_order=p))
    for k, ref in (("A", "round 2"), ("B", "B0")):
        m, lo, hi = interval([dogs[k][d] - dogs[ref][d] for d in D.dogs])
        rows.append(dict(version=f"{k} minus {ref}", mean=m, low=lo, high=hi))
    table = pd.DataFrame(rows).round(4)
    print(len(D.y), "recordings,", len(D.log_gap), "gaps\n", table.to_string(index=False))
    print(pd.DataFrame(dogs).round(3).to_string())
    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(dogs).round(4).rename_axis("dog").to_csv(out / "by_dog.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
