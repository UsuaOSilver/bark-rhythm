"""Surprisal of a gap, given the gaps before it.

The way orders are blended follows the variable-order model in
github.com/UsuaOSilver/groove-surprisal (src/groove_surprisal/ngram.py). Two changes for barks:
the symbols are gap sizes, not drum hits, and there is no bar position.
"""
import numpy as np

BINS = 4       # gaps sorted into 4 equal groups, by size, on training dogs
ORDER = 2      # look back at most 2 gaps
ALPHA = 1.0
BETA = 1.0


def bin_edges(log_gap):
    return np.quantile(log_gap, np.arange(1, BINS) / BINS)


def contexts(symbol, clip):
    """For each gap: the gap before it and the one before that, or -1 at the start of a clip."""
    b1, b2 = np.full(len(symbol), -1), np.full(len(symbol), -1)
    same1 = clip[1:] == clip[:-1]
    b1[1:][same1] = symbol[:-1][same1]
    same2 = clip[2:] == clip[:-2]
    b2[2:][same2] = symbol[:-2][same2]
    return b1, b2


def count(symbol, b1, b2):
    """How often each gap size follows each context."""
    c0 = np.bincount(symbol, minlength=BINS).astype(float)
    i = b1 >= 0
    c1 = np.bincount(b1[i] * BINS + symbol[i], minlength=BINS ** 2).reshape(BINS, BINS).astype(float)
    i = b2 >= 0
    c2 = np.bincount((b2[i] * BINS + b1[i]) * BINS + symbol[i], minlength=BINS ** 3)
    return c0, c1, c2.reshape(BINS, BINS, BINS).astype(float)


def blend(c, p, d):
    n = c.sum(-1, keepdims=True)
    return np.where(n > 0, (c + d * p) / np.maximum(n + d, 1e-12), p)


def tables(c0, c1, c2):
    """Chance of each gap size with no context, one gap of context, and two."""
    p0 = blend(c0, np.full(BINS, 1 / BINS), BETA)
    p1 = blend(c1, p0[None, :], ALPHA * np.count_nonzero(c0))
    d = ALPHA * np.count_nonzero(c1, axis=-1)[None, :, None]
    p2 = blend(c2, p1[None, :, :], np.maximum(d, 1e-9))
    return p0, p1, p2


def surprisal(tab, symbol, b1, b2):
    """Bits of surprise per gap: with no context, and with all the context there is."""
    p0, p1, p2 = tab
    plain = -np.log2(p0[symbol])
    full = plain.copy()
    i = (b1 >= 0) & (b2 < 0)
    full[i] = -np.log2(p1[b1[i], symbol[i]])
    i = b2 >= 0
    full[i] = -np.log2(p2[b2[i], b1[i], symbol[i]])
    return plain, full
