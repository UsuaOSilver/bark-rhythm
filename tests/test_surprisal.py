"""Surprisal must notice order when it is there, and lose it when the gaps are shuffled."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import round3
from surprisal import bin_edges, contexts, count, surprisal, tables


def test_chances_add_up_to_one():
    rng = np.random.default_rng(0)
    s, clip = rng.integers(0, 4, 60), np.repeat(np.arange(6), 10)
    for p in tables(*count(s, *contexts(s, clip))):
        assert np.allclose(p.sum(-1), 1)


def test_context_stops_at_the_cut():
    b1, b2 = contexts(np.array([1, 2, 3, 0]), np.array([0, 0, 0, 1]))
    assert b1.tolist() == [-1, 1, 2, -1] and b2.tolist() == [-1, -1, 1, -1]


def made_up(seed, ordered):
    """Every situation has the same gaps. Only the order differs."""
    rng, rows = np.random.default_rng(seed), []
    for d in range(10):
        for k, sit in enumerate(["disturbance", "isolation", "play"]):
            for r in range(6):
                g = np.sort(rng.lognormal(-1, 0.6, 16))
                if ordered and k == 1:
                    g = np.ravel(np.column_stack([g[:8], g[8:]]))      # short, long, short, long
                elif not (ordered and k == 0):
                    g = rng.permutation(g)
                t = np.concatenate([[0], np.cumsum(g + 0.2)])
                rows += [dict(dog=f"d{d}", situation=sit, recording=f"{sit[0]}{r}", clip=f"{d}{sit}{r}", start=x, end=x + 0.2) for x in t]
    return round3.Data(round3.gap_table(pd.DataFrame(rows)))


def test_order_is_found_and_shuffling_kills_it():
    D = made_up(0, True)
    real, mixed = round3.run(D, D.log_gap), round3.run(D, D.shuffled(np.random.default_rng(1)))
    for k, least in (("A", 0.65), ("B", 0.8)):
        assert np.mean(list(real[k].values())) > least
        assert np.mean(list(mixed[k].values())) < 0.5


def test_no_order_no_gain():
    s = [np.mean(list(round3.run(D, D.log_gap)["A"].values())) for D in (made_up(i, False) for i in range(8))]
    assert abs(np.mean(s) - 1 / 3) < 0.05
