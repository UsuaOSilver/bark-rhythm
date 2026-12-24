"""Find barks in one clip. All settings were fixed on made-up audio before any real clip was opened."""
import numpy as np

HOP_S = 0.005        # loudness is measured every 5 ms
WIN_S = 0.010        # over a 10 ms window
DROP_DB = 20.0       # a bark is anything within 20 dB of the loudest point in the clip
NOISE_DB = 6.0       # and at least 6 dB above the clip's quiet level
MERGE_S = 0.050      # quiet spots shorter than 50 ms are inside one bark
MIN_BARK_S = 0.030   # sounds shorter than 30 ms are dropped
SILENT_DB = -90.0    # a clip that never gets louder than this is empty


def loudness_db(x, sr):
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x - x.mean()
    hop, win = max(1, round(HOP_S * sr)), max(1, round(WIN_S * sr))
    if len(x) < win:
        return np.array([])
    total = np.concatenate([[0.0], np.cumsum(x * x)])
    start = np.arange(0, len(x) - win + 1, hop)
    return 10 * np.log10((total[start + win] - total[start]) / win + 1e-12)


def find_barks(x, sr):
    """Return an array of (start, end) in seconds, one row per bark."""
    db = loudness_db(x, sr)
    if len(db) == 0:
        return np.empty((0, 2))
    quiet, peak = np.percentile(db, 10), db.max()
    if peak < SILENT_DB:
        return np.empty((0, 2))
    level = peak - DROP_DB
    # only trust the quiet level when the clip has real quiet in it
    if peak - quiet > DROP_DB / 2:
        level = max(level, quiet + NOISE_DB)
    on = np.concatenate([[False], db > level, [False]])
    edge = np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2)
    spans = [[a * HOP_S, b * HOP_S + WIN_S - HOP_S] for a, b in edge]
    merged = []
    for s, e in spans:
        if merged and s - merged[-1][1] < MERGE_S:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return np.array([m for m in merged if m[1] - m[0] >= MIN_BARK_S]).reshape(-1, 2)
