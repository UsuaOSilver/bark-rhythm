"""Shared by rounds 2 to 4: features from gaps, a small classifier, and whole-dog hold-out."""
import numpy as np
import pandas as pd

SITUATIONS = ["disturbance", "isolation", "play"]
MIN_GAPS = 2         # a recording needs 2 gaps
FLOOR_S = 0.010      # barks that touch or overlap count as a 10 ms gap


def gap_table(marks):
    """One row per gap. Gaps are only taken inside a clip, never across a cut."""
    m = marks.sort_values(["dog", "clip", "start"])
    before = m.groupby(["dog", "clip"])["end"].shift()
    g = m.assign(gap=(m["start"] - before).clip(lower=FLOOR_S)).dropna(subset=["gap"])
    return g.assign(log_gap=np.log10(g["gap"]))


def recordings(gaps, features):
    """One row per recording: dog, situation and the features asked for."""
    rows = []
    for (dog, sit, rec), g in gaps.groupby(["dog", "situation", "recording"]):
        if len(g) >= MIN_GAPS:
            rows.append(dict(dog=dog, situation=sit, recording=rec, n_gaps=len(g), **features(g)))
    return pd.DataFrame(rows)


def gap_features(g):
    """The typical gap and how much the gaps vary."""
    return dict(typical=g["log_gap"].median(), spread=g["log_gap"].std())


def fit_predict(X, y, X_new, n_classes):
    """Linear discriminant with equal weight for each situation. Nothing to tune."""
    mean, sd = X.mean(0), X.std(0) + 1e-9
    X, X_new = (X - mean) / sd, (X_new - mean) / sd
    centre = np.array([X[y == k].mean(0) if (y == k).any() else np.full(X.shape[1], 1e6)
                       for k in range(n_classes)])
    within = X - centre[y]
    cov = within.T @ within / max(1, len(X) - n_classes) + 1e-3 * np.eye(X.shape[1])
    w = np.linalg.solve(cov, centre.T)
    return (X_new @ w - 0.5 * (centre.T * w).sum(0)).argmax(1)


def hold_out_dogs(X, y, dog, n_classes):
    """Predict each dog from a model that never saw it."""
    pred = np.empty(len(y), int)
    for d in np.unique(dog):
        new = dog == d
        pred[new] = fit_predict(X[~new], y[~new], X[new], n_classes)
    return pred


def by_dog(y, pred, dog):
    """Balanced accuracy for each dog: average the hit rate over the situations it has."""
    return {d: np.mean([(pred[(dog == d) & (y == k)] == k).mean() for k in np.unique(y[dog == d])])
            for d in np.unique(dog)}


def shuffled(score, y, dog, n, seed=0):
    """Scores when situations are shuffled inside each dog."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        s = y.copy()
        for d in np.unique(dog):
            i = np.flatnonzero(dog == d)
            s[i] = y[rng.permutation(i)]
        out.append(score(s))
    return np.array(out)


def interval(values):
    """Mean and 95% t interval over dogs."""
    from scipy.stats import t
    v = np.asarray(values, float)
    half = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half
