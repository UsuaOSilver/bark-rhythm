"""Bark counter against made-up audio where the answer is known. No real clips."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from barks import find_barks

SR = 48000


def fake_clip(gaps, bark_s=0.15, snr_db=35, pad=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = int(bark_s * SR)
    t = np.arange(n) / SR
    shape = np.sin(np.pi * np.arange(n) / n) ** 0.5
    parts, starts, now = [np.zeros(int(pad * SR))], [], pad
    for gap in [*gaps, None]:
        loud = rng.uniform(0.6, 1.0)
        bark = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((600, 1200, 1800), 1))
        parts.append(loud * shape * (bark / 1.8 + 0.3 * rng.standard_normal(n)))
        starts.append(now)
        now += bark_s
        if gap is not None:
            parts.append(np.zeros(int(gap * SR)))
            now += gap
    parts.append(np.zeros(int(pad * SR)))
    x = np.concatenate(parts)
    noise = 0.4 * 10 ** (-snr_db / 20)
    return x + noise * rng.standard_normal(len(x)), np.array(starts)


def test_counts_and_gaps():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        gaps = rng.uniform(0.12, 3.5, rng.integers(1, 10))
        x, starts = fake_clip(gaps, seed=seed)
        b = find_barks(x, SR)
        assert len(b) == len(starts), (seed, len(b), len(starts))
        assert np.abs(b[:, 0] - starts).max() < 0.02
        assert np.abs((b[1:, 0] - b[:-1, 1]) - gaps).max() < 0.03


def test_noisy_clip():
    x, starts = fake_clip([0.4, 0.8, 0.3], snr_db=20)
    assert len(find_barks(x, SR)) == 4


def test_single_bark_and_tight_trim():
    assert len(find_barks(fake_clip([])[0], SR)) == 1
    assert len(find_barks(fake_clip([], pad=0.0)[0], SR)) == 1


def test_silence():
    assert len(find_barks(np.zeros(SR), SR)) == 0
