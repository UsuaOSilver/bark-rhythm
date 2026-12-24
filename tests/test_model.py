"""The hold-out test on made-up dogs: it must find a real signal and must not invent one."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from model import by_dog, gap_table, hold_out_dogs, shuffled


def made_up(signal, seed):
    rng = np.random.default_rng(seed)
    dog = np.repeat([f"d{i}" for i in range(10)], 18)
    y = np.tile(np.repeat([0, 1, 2], 6), 10)
    own = np.repeat(rng.normal(0, 1, (10, 2)), 18, axis=0)      # each dog has its own habits
    X = own + rng.normal(0, 1, (180, 2)) + signal * np.array([[0, 0], [3, 0], [0, 3]])[y]
    return X, y, dog


def score(X, y, dog):
    return np.mean(list(by_dog(y, hold_out_dogs(X, y, dog, 3), dog).values()))


def test_no_signal_is_chance():
    s = [score(*made_up(0, i)) for i in range(40)]
    assert abs(np.mean(s) - 1 / 3) < 0.02


def test_signal_is_found():
    X, y, dog = made_up(1, 0)
    s = score(X, y, dog)
    assert s > 0.6
    assert (shuffled(lambda k: score(X, k, dog), y, dog, 50) < s).all()


def test_gaps_never_cross_a_cut():
    m = pd.DataFrame(dict(dog="d", situation="play", recording="p1", clip=["a", "a", "b", "b"],
                          start=[0.0, 1.0, 0.0, 0.5], end=[0.2, 1.2, 0.2, 0.7]))
    assert np.allclose(gap_table(m)["gap"], [0.8, 0.3])
