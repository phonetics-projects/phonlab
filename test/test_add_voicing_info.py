"""Tests for phonlab.add_voicing_info."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import phonlab as phon

AUDIO = Path(phon.__file__).parent / 'data' / 'example_audio' / 'sf3_cln.wav'


@pytest.fixture(scope='module')
def audio():
    return phon.loadsig(AUDIO, chansel=[0])


@pytest.fixture(scope='module')
def fmts(audio):
    return phon.LPC_formants(*audio)


def test_filters_voiceless_frames(audio, fmts):
    before = fmts.copy()
    out = phon.add_voicing_info(*audio, fmts, voiced_only=['F1', 'F2', 'F3', 'F4'])
    pd.testing.assert_frame_equal(fmts, before)     # the input is not changed
    voiced = out['voiced'].astype(bool)
    assert voiced.any() and (~voiced).any()
    assert out.loc[~voiced, ['F1', 'F2', 'F3', 'F4']].isna().all().all()
    np.testing.assert_array_equal(out.loc[voiced, 'F1'], fmts.loc[voiced, 'F1'])
    np.testing.assert_array_equal(out['F5'], fmts['F5'])    # not in voiced_only
    assert {'probv', 'per', 'cpp', 'amp', 'f0'} <= set(out.columns)


def test_keeps_f0_of_input_and_replaces_voicing(audio):
    f0df = phon.get_f0(*audio)
    out = phon.add_voicing_info(*audio, f0df, voiced_only='f0')
    voiced = out['voiced'].astype(bool)
    np.testing.assert_array_equal(out.loc[voiced, 'f0'], f0df.loc[voiced, 'f0'])
    # a second call with another threshold replaces probv and voiced
    again = phon.add_voicing_info(*audio, out, threshold=0.99, voiced_only=None)
    assert again['voiced'].sum() < voiced.sum()
    assert list(again.columns).count('voiced') == 1


def test_nothing_is_removed_by_default(audio, fmts):
    out = phon.add_voicing_info(*audio, fmts)
    assert (~out['voiced'].astype(bool)).any()
    pd.testing.assert_frame_equal(out[fmts.columns], fmts)


def test_scale_is_passed_to_vad(audio, fmts):
    x, fs = audio
    loud = phon.add_voicing_info(x, fs, fmts, scale=None)['amp']
    quiet = phon.add_voicing_info(x / 10, fs, fmts, scale=None)['amp']
    above_floor = quiet > -79       # with scale=None, amp is floored at -80 dB
    np.testing.assert_allclose(quiet[above_floor], loud[above_floor] - 20, atol=0.1)


def test_missing_columns(audio, fmts):
    with pytest.raises(KeyError, match='F4'):
        phon.add_voicing_info(*audio, fmts.drop(columns='F4'), voiced_only=['F1', 'F4'])
    with pytest.raises(KeyError, match='sec'):
        phon.add_voicing_info(*audio, fmts.drop(columns='sec'))


def test_df_from_other_audio(audio, fmts):
    x, fs = audio
    with pytest.raises(ValueError):
        phon.add_voicing_info(x[:len(x) // 2], fs, fmts)
    with pytest.warns(UserWarning, match='covers'):
        phon.add_voicing_info(x, fs // 3, fmts)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        phon.add_voicing_info(x, fs, fmts)


def test_medianF0_uses_voiced_frames(audio):
    x, fs = audio
    f0df = phon.get_f0(x, fs)
    voiced = phon.add_voicing_info(x, fs, f0df)['voiced'].astype(bool)
    at_90 = phon.VAD(x, fs, threshold=0.9)
    at_90 = phon.align_timeseries(f0df, at_90, other_columns=['voiced'])['voiced'].astype(bool)
    expected = np.nanmedian(f0df.f0[at_90])
    shs = phon.get_f0_shs(x, fs, f0_range=[63, 400])  # the tracker and range used when df is not given
    shs_90 = phon.align_timeseries(shs, phon.VAD(x, fs, threshold=0.9), other_columns=['voiced'])['voiced'].astype(bool)
    assert phon.get_medianF0(x, fs) == np.nanmedian(shs.f0[shs_90])
    assert phon.get_medianF0(x, fs, df=f0df.rename(columns={'f0': 'F0'})) == expected
    assert phon.get_medianF0(df=f0df) == np.nanmedian(f0df.f0)
    assert phon.get_medianF0(df=f0df.assign(voiced=voiced)) == np.nanmedian(f0df.f0[voiced])


def test_medianF0_bad_input():
    with pytest.raises(ValueError):
        phon.get_medianF0()
    with pytest.raises(KeyError, match='F0'):
        phon.get_medianF0(df=pd.DataFrame({'sec': [0.1]}))
    assert np.isnan(phon.get_medianF0(np.zeros(16000), 16000))
