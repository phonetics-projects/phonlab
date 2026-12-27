"""VAD() predicts voicing from a low band amplitude envelope and cepstral peak prominence."""
import importlib.resources
import warnings

import numpy as np
import pytest

import phonlab as phon
from phonlab.acoustic.vad import vad_features

warnings.filterwarnings("ignore")


def _load(name):
    f = importlib.resources.files('phonlab') / 'data' / 'example_audio' / name
    return phon.loadsig(f, chansel=[0])


@pytest.fixture(scope="module")
def im12():
    return _load('im_twelve.wav')


def test_columns_and_grid(im12):
    df = phon.VAD(*im12, step=0.005)
    assert list(df.columns) == ['sec', 'f0', 'cpp', 'amp', 'per', 'probv', 'voiced']
    assert np.allclose(np.diff(df.sec), 0.005, atol=1e-4)      # the frames of CPP()
    assert np.isfinite(df[['cpp', 'amp', 'per', 'probv']]).all().all()
    assert ((df.probv >= 0) & (df.probv <= 1)).all()
    assert (df.voiced == (df.probv > 0.8)).all()


def test_features_are_on_the_cpp_frames(im12):
    df = vad_features(*im12)
    y, fs = phon.prep_audio(*im12, target_fs=8000)
    cpp = phon.CPP(y, fs, target_fs=fs, norm=False, smooth=0, f0_range=[63, 400], scale=None)
    assert np.array_equal(df.sec, cpp.sec) and np.allclose(df.cpp, cpp.cpp, atol=0.1)
    assert list(df.columns) == ['sec', 'f0', 'cpp', 'amp', 'per'] and np.isfinite(df).all().all()


def test_silence_is_finite_and_unvoiced():
    # all-zero frames give cpp == 0 (CPP replaces NaN by 0) and an all-zero envelope
    df = phon.VAD(np.zeros(16000), 16000)
    assert np.isfinite(df[['cpp', 'amp', 'probv']]).all().all()
    assert not df.voiced.any()


def test_voiced_runs_follow_the_textgrid(im12):
    """nonzero_groups() turns VAD()'s frame decisions into the voiced stretches of im_twelve.wav."""
    df = phon.VAD(*im12)
    phones = phon.tg_to_df(importlib.resources.files('phonlab') / 'data' / 'example_audio' / 'im_twelve.TextGrid')[1]
    runs = phon.nonzero_groups(df.voiced, minlen=4)
    assert 3 <= len(runs) <= 8 and all(len(r) >= 4 for r in runs)
    # Each vowel midpoint lies in exactly one voiced run; the middle of a voiceless stop lies in none.
    for _, p in phones.iterrows():
        i = np.argmin(np.abs(df.sec - (p.t1 + p.t2) / 2))     # the frame nearest the midpoint
        n = len(phon.nonzero_groups(df.voiced, containing=i))
        if p.phone in ('ay', 'eh', 'iy', 'aa', 'aw'):
            assert n == 1, p.phone
        elif p.phone in ('t', 'k'):
            assert n == 0, p.phone
    # Dropping short runs and bridging short gaps (the docstring example) leaves neither behind.
    clean = np.zeros(len(df), dtype=bool)
    for run in runs:
        clean[run] = True
    for gap in phon.nonzero_groups(~clean):
        if len(gap) < 4 and gap[0] > 0 and gap[-1] < len(clean) - 1:
            clean[gap] = True
    assert all(len(r) >= 4 for r in phon.nonzero_groups(clean))
    assert all(len(g) >= 4 for g in phon.nonzero_groups(~clean) if g[0] > 0 and g[-1] < len(clean) - 1)
    assert (clean != df.voiced.to_numpy()).mean() < 0.05   # cleaning touches only a few frames


def test_noise_only_input_is_finite():
    # amp and cpp are relative to the file's own peak, so noise-only audio is not reliably unvoiced
    y = np.random.default_rng(0).normal(0, 1e-9, 16000)
    assert np.isfinite(phon.VAD(y, 16000)[['cpp', 'amp', 'probv']]).all().all()


def test_noise_is_not_voiced():
    """Noise alone is scaled to the level of speech, so it is its lack of periodicity that rejects it."""
    rng = np.random.default_rng(1)
    white = rng.standard_normal(32000)
    spectrum = np.fft.rfft(white)
    pink = np.fft.irfft(spectrum / np.sqrt(np.arange(len(spectrum)) + 1), len(white))
    for noise in (white, pink, 1e-5 * white):
        df = phon.VAD(noise / 10, 16000)
        assert df.voiced.mean() < 0.15
        assert (df.probv[df.per <= 0.55] == 0).all()
