"""get_f0_range() and `f0_range=None` in the pitch trackers."""
import inspect
import warnings

import numpy as np
import pytest

import phonlab as phon
from phonlab.acoustic.get_f0_ import get_f0_ac

TRACKERS = [phon.get_f0, get_f0_ac, phon.get_f0_srh, phon.get_f0_acd, phon.get_f0_shs, phon.CPP, phon.HNR]
FS = 16000


def voice(f0, dur):
    """A vowel-like signal: harmonics of f0 with 1/k amplitudes, and a little noise."""
    t = np.arange(int(dur * FS)) / FS
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 20))
    return 0.3 * x + np.random.default_rng(0).normal(0, 0.001, len(t))


def test_only_the_top_is_fitted():
    low, high = phon.get_f0_range(voice(120, 12), FS)
    assert low == 60 and high == pytest.approx(210, abs=4)
    assert phon.get_f0_range(voice(120, 12), FS, default=[50, 500])[0] == 50


def test_too_little_speech_gives_the_default():
    with pytest.warns(UserWarning, match='s of speech'):
        assert phon.get_f0_range(voice(120, 8), FS) == [60, 400]
    with pytest.warns(UserWarning):
        assert phon.get_f0_range(np.zeros(10), FS, default=[50, 500]) == [50, 500]


def test_long_audio_is_sampled():
    x = voice(120, 75)
    assert phon.get_f0_range(x, FS) == phon.get_f0_range(x[:12 * FS], FS)


@pytest.mark.parametrize("func", TRACKERS, ids=lambda f: f.__name__)
def test_none_is_the_same_as_the_chosen_range(func):
    x = voice(120, 12)
    f0_range = phon.get_f0_range(x, FS)
    auto, given = func(x, FS, f0_range=None), func(x, FS, f0_range=f0_range)
    assert auto.equals(given)
    assert auto.attrs['f0_range'] == given.attrs['f0_range'] == f0_range


def test_defaults():
    for func in (phon.CPP, phon.get_f0_shs):
        assert inspect.signature(func).parameters['f0_range'].default is None
    for func in (phon.get_f0, phon.get_f0_srh, phon.get_f0_acd, phon.HNR):
        assert inspect.signature(func).parameters['f0_range'].default is not None


def test_cpp_on_short_audio_uses_the_old_default():
    x = voice(120, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert phon.CPP(x, FS).equals(phon.CPP(x, FS, f0_range=[60, 400]))


@pytest.mark.parametrize("top, length", [(220, 0.06), (400, 0.04)])
def test_shs_window_depends_on_the_top_of_the_range(top, length):
    x = voice(120, 1)
    assert phon.get_f0_shs(x, FS, f0_range=[60, top]).equals(phon.get_f0_shs(x, FS, f0_range=[60, top], length=length))
