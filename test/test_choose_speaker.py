"""Tests for choose_speaker() and IFC_formants(speaker=-1)."""
import importlib.resources

import numpy as np
import pandas as pd
import pytest
from scipy.signal import resample_poly

import phonlab as phon


def _load(name):
    path = importlib.resources.files('phonlab') / 'data' / 'example_audio' / name
    return phon.loadsig(path, chansel=[0])


@pytest.mark.parametrize('name, expected', [('sf3_cln.wav', 1), ('three_plus_five.wav', 0)])
def test_chooses_preset(name, expected):
    x, fs = _load(name)
    speaker, deltaF = phon.choose_speaker(x, fs)
    assert speaker == expected
    assert (deltaF < 1090) == (speaker == 0)


def test_start_and_end_select_the_stretch():
    x, fs = _load('sf3_cln.wav')
    y, fs2 = _load('three_plus_five.wav')
    y = resample_poly(y, fs, fs2)
    both = np.concatenate((x, y))
    split = len(x) / fs
    assert phon.choose_speaker(both, fs, end=split)[0] == 1
    assert phon.choose_speaker(both, fs, start=split)[0] == 0
    assert phon.choose_speaker(x, fs, end=1000) == phon.choose_speaker(x, fs)


def test_empty_selection_raises():
    x, fs = _load('sf3_cln.wav')
    with pytest.raises(ValueError, match='selects no audio'):
        phon.choose_speaker(x, fs, start=100)


def test_silence_and_very_short_audio_fall_back_to_0():
    with pytest.warns(UserWarning, match='no voiced frames'):
        speaker, deltaF = phon.choose_speaker(np.zeros(16000), 16000)
    assert speaker == 0 and np.isnan(deltaF)
    with pytest.warns(UserWarning, match='too short'):
        speaker, deltaF = phon.choose_speaker(np.zeros(100), 16000)
    assert speaker == 0 and np.isnan(deltaF)


def test_ifc_speaker_minus_1():
    x, fs = _load('sf3_cln.wav')
    pd.testing.assert_frame_equal(phon.IFC_formants(x, fs, speaker=-1),
                                  phon.IFC_formants(x, fs, speaker=1))
