"""Tests for the polarity heuristic of prep_audio() and its use in gci()."""
import importlib.resources

import numpy as np
import pytest

import phonlab as phon

# recordings whose first difference is clearly skewed, so that the polarity can be told
FILES = ["three_plus_five.wav", "F1_bha24_1.wav", "FR_patte_pente.wav"]


def load(name):
    return phon.loadsig(importlib.resources.files("phonlab") / "data" / "example_audio" / name, chansel=[0])


@pytest.mark.parametrize("name", FILES)
def test_prep_audio_gives_the_same_polarity_for_inverted_audio(name):
    x, fs = load(name)
    a = phon.prep_audio(x, fs, target_fs=16000, fix_polarity=True, scale=False, add_tiny_noise=False)[0]
    b = phon.prep_audio(-x, fs, target_fs=16000, fix_polarity=True, scale=False, add_tiny_noise=False)[0]
    np.testing.assert_allclose(a, b)


def test_prep_audio_leaves_audio_alone_when_the_evidence_is_weak():
    x, fs = load("im_twelve.wav")     # skewness of the first difference is between -0.1 and 0
    for sig in (x, -x):
        kw = dict(target_fs=16000, scale=False, add_tiny_noise=False)
        np.testing.assert_array_equal(phon.prep_audio(sig, fs, fix_polarity=True, **kw)[0],
                                      phon.prep_audio(sig, fs, **kw)[0])


def test_prep_audio_silence_is_left_alone():
    y = phon.prep_audio(np.zeros(100), 16000, target_fs=16000, fix_polarity=True, add_tiny_noise=False)[0]
    np.testing.assert_array_equal(y, np.zeros(100))


def test_gci_finds_the_same_instants_in_inverted_audio():
    x, fs = load("F1_bha24_1.wav")
    a, mbs_a, resid_a = phon.gci(x, fs, f0median=200, scale=False)
    b, mbs_b, resid_b = phon.gci(-x, fs, f0median=200, scale=False)
    # prep_audio() adds a little random noise to silent samples, so allow a few instants to differ
    assert np.isin(np.round(a.sec, 4), np.round(b.sec, 4)).mean() > 0.95
    assert np.dot(mbs_a, mbs_b) > 0 and np.dot(resid_a, resid_b) > 0


def test_gci_fix_polarity_false_does_not_invert():
    x, fs = load("sf3_cln.wav")
    mbs_a = phon.gci(x, fs, f0median=200, fix_polarity=False)[1]
    mbs_b = phon.gci(-x, fs, f0median=200, fix_polarity=False)[1]
    assert np.dot(mbs_a, mbs_b) < 0
