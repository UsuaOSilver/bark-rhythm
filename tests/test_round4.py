"""Round 4 code on made-up barks: a shared signal must carry over to new dogs, noise must not."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import round4


def made_up(seed, signal, names, clips=12):
    rng, rows = np.random.default_rng(seed), []
    for d in names:
        for sit, shift in (("disturbance", 0.0), ("play", signal)):
            for c in range(clips):
                t = np.concatenate([[0], np.cumsum(rng.lognormal(-1.8 + shift, 0.4, 8) + 0.15)])
                rows += [dict(dog=d, situation=sit, recording=f"{sit}{c}", clip=f"{d}{sit}{c}", start=x, end=x + 0.15) for x in t]
    return pd.DataFrame(rows)


def test_transfer(monkeypatch):
    monkeypatch.setattr(round4, "SHUFFLES", 50)
    first, new = [f"a{i}" for i in range(10)], [f"dog_{i}" for i in range(20)]
    yes = round4.part2(made_up(0, 0.6, first), made_up(1, 0.6, new))[0].set_index("test")["mean"]
    no = round4.part2(made_up(2, 0.0, first), made_up(3, 0.0, new))[0].set_index("test")["mean"]
    assert (yes > 0.7).all()
    assert (abs(no - 0.5) < 0.08).all()


def test_fair_cut_drops_long_silences():
    g = pd.DataFrame(dict(gap=[0.2, 0.5, 0.6]))
    assert round4.fair_cut(g, 0.5).gap.tolist() == [0.2, 0.5]
