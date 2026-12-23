"""Tests for phonlab.prep_audio, including golden output comparisons."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from phonlab.utils.prep_audio_ import prep_audio, DEFAULT_PEAK

sys.path.insert(0, str(Path(__file__).parent))
from make_prep_audio_golden import CASES, FS, make_input  # noqa: E402

GOLDEN = np.load(Path(__file__).parent / "golden" / "prep_audio_golden.npz")


def dbfs(y):
    return 20 * np.log10(np.max(np.abs(y)))


@pytest.fixture
def x():
    return make_input()


#### Golden data ####

def test_golden_input_unchanged(x):
    """The generator still produces the signal the golden data was made from."""
    np.testing.assert_allclose(x, GOLDEN["input"], rtol=0, atol=1e-12)  # tolerate float noise across numpy/scipy versions


@pytest.mark.parametrize("name", list(CASES))
def test_golden(x, name):
    """prep_audio output matches the stored golden output."""
    y, fs = prep_audio(x, FS, add_tiny_noise=False, **CASES[name])
    assert fs == int(GOLDEN[name + "_fs"])
    assert y.shape == GOLDEN[name].shape
    assert y.dtype == GOLDEN[name].dtype
    np.testing.assert_allclose(y, GOLDEN[name], atol=1e-6)


#### scale ####

def test_scale_true_peaks_at_minus_1_dbfs(x):
    """scale=True puts the absolute peak at 0.89125."""
    y, _ = prep_audio(x, FS, target_fs=None, scale=True)
    assert np.max(np.abs(y)) == pytest.approx(0.89125)
    assert dbfs(y) == pytest.approx(-1.0, abs=1e-3)


def test_scale_uses_absolute_peak(x):
    """A negative peak larger than the positive peak sets the scaling."""
    assert -np.min(x) > np.max(x)
    y, _ = prep_audio(x, FS, target_fs=None, scale=True)
    assert np.min(y) == pytest.approx(-0.89125)
    assert np.max(y) < 0.89125


@pytest.mark.parametrize("db", [0, -3, -6, -20, -0.5])
def test_scale_dbfs(x, db):
    """A numeric scale value sets the absolute peak to that many dBFS."""
    y, _ = prep_audio(x, FS, target_fs=None, scale=db)
    assert dbfs(y) == pytest.approx(db, abs=1e-6)
    assert np.max(np.abs(y)) == pytest.approx(10 ** (db / 20))


def test_scale_numpy_bool(x):
    """np.True_ is treated like True, not as +1 dBFS."""
    y1, _ = prep_audio(x, FS, target_fs=None, scale=np.True_)
    y2, _ = prep_audio(x, FS, target_fs=None, scale=True)
    np.testing.assert_array_equal(y1, y2)


def test_scale_numpy_false(x):
    """np.False_ is treated like False, not as True."""
    y, _ = prep_audio(x, FS, target_fs=None, scale=np.False_)
    np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("off", [False, None])
def test_scale_off(x, off):
    """scale=False or None leaves the amplitude alone."""
    y, _ = prep_audio(x, FS, target_fs=None, scale=off)
    np.testing.assert_array_equal(y, x)


def test_scale_silence_is_not_nan():
    """An all-zero signal is not divided by its (zero) peak."""
    y, _ = prep_audio(np.zeros(1000), 16000, target_fs=None, scale=-3, add_tiny_noise=False)
    assert np.all(y == 0)
    y, _ = prep_audio(np.zeros(1000), 16000, target_fs=None, scale=True, add_tiny_noise=False)
    assert np.all(y == 0)


def test_input_not_modified(x):
    """prep_audio does not change the caller's array."""
    orig = x.copy()
    prep_audio(x, FS, target_fs=None, scale=-3)
    np.testing.assert_array_equal(x, orig)


#### integer conversion ####

def test_int_output_no_warning(x):
    """A signal within full scale converts to int16 without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = prep_audio(x, FS, target_fs=None, scale=-1, outtype="int")
    assert y.dtype == np.int16
    assert np.max(np.abs(y)) == round(0.89125 * 32767)


def test_int_full_scale(x):
    """scale=0 reaches 32767 (full scale) without a warning or wraparound."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = prep_audio(x, FS, target_fs=None, scale=0, outtype="int")
    assert np.max(np.abs(y)) == 32767


def test_int_clipping_warns_and_clips(x):
    """Positive gain beyond full scale warns, and clips rather than wrapping around."""
    with pytest.warns(UserWarning, match="clipped"):
        y, _ = prep_audio(x, FS, target_fs=None, scale=+3, outtype="int")
    assert y.dtype == np.int16
    assert np.min(y) == -32767          # the negative peak, clipped to full scale
    assert np.max(y) <= 32767
    assert np.all(np.sign(y[np.abs(x) > 0.15]) == np.sign(x[np.abs(x) > 0.15]))   # no sign flips from wraparound


def test_int_clipping_from_preemphasis_warns():
    """Pre-emphasis applied after scaling can push the peak over full scale."""
    nyquist = np.tile([1.0, -1.0], 500)   # pre-emphasis of 1.0 doubles the amplitude of this signal
    with pytest.warns(UserWarning, match="clipped"):
        y, _ = prep_audio(nyquist, FS, target_fs=None, scale=0, preemph=1.0, outtype="int")
    assert np.max(np.abs(y)) == 32767


def test_float_output_not_clipped_or_warned(x):
    """Float output may exceed full scale: no clipping, no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = prep_audio(x, FS, target_fs=None, scale=+6)
    assert dbfs(y) == pytest.approx(6.0, abs=1e-6)


#### peak="voiced" ####

import importlib.resources
import phonlab as phon


def _speech_with_artifact(kind):
    """The first 2 s of a real utterance, with an artifact added in its quietest stretch, as (x, fs, speech_peak, index)."""
    path = importlib.resources.files('phonlab') / 'data/example_audio/sf3_cln.wav'
    x, fs = phon.loadsig(str(path), chansel=[0])
    x = np.array(x[:2 * fs], dtype=np.float64)
    speech_peak = np.max(np.abs(x))
    w = fs // 5
    quiet = int(np.argmin(np.convolve(x ** 2, np.ones(w), 'valid'))) + w // 2
    if kind == 'click':
        x[quiet] = 4 * speech_peak
    elif kind == 'burst':    # 5 ms of noise
        n = int(0.005 * fs)
        x[quiet:quiet + n] = 3 * speech_peak * np.random.default_rng(0).uniform(-1, 1, n)
    return x, fs, speech_peak, quiet


@pytest.mark.parametrize("kind", ["click", "burst"])
def test_peak_voiced_ignores_a_click_or_burst(kind):
    x, fs, speech_peak, quiet = _speech_with_artifact(kind)
    y_abs, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False, peak="absolute")
    y_voiced, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False, peak="voiced")
    assert np.max(np.abs(y_abs)) == pytest.approx(DEFAULT_PEAK)
    assert np.max(np.abs(y_abs[:quiet - 1])) < 0.5 * np.max(np.abs(y_abs))   # speech is small next to the artifact
    # the loudest speech sample is at -1 dBFS, and the artifact is above that
    away = np.ones(len(x), bool); away[quiet - 2:quiet + int(0.006 * fs)] = False
    assert np.max(np.abs(y_voiced[away])) == pytest.approx(DEFAULT_PEAK, rel=1e-3)
    assert np.max(np.abs(y_voiced)) > 2 * DEFAULT_PEAK
    assert np.max(np.abs(y_voiced[away])) == pytest.approx(np.max(np.abs(x[away])) / speech_peak * DEFAULT_PEAK, rel=1e-3)


def test_peak_voiced_equals_absolute_when_the_loudest_peak_is_speech():
    x, fs, _, _ = _speech_with_artifact(None)
    a, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False, peak="absolute")
    v, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False, peak="voiced")
    np.testing.assert_allclose(a, v)


def test_peak_voiced_uses_the_dbfs_target():
    x, fs, speech_peak, quiet = _speech_with_artifact('click')
    y, _ = prep_audio(x, fs, target_fs=None, scale=-6, add_tiny_noise=False, peak="voiced")
    away = np.ones(len(x), bool); away[quiet - 2:quiet + 3] = False
    assert np.max(np.abs(y[away])) == pytest.approx(10 ** (-6 / 20), rel=1e-3)


def test_peak_voiced_falls_back_to_the_overall_peak_with_a_warning():
    x = 1e-4 * np.random.default_rng(0).standard_normal(16000)   # one second of quiet noise with some clicks in it
    x[[2000, 6000, 9000, 13000]] = [1.0, -0.8, 0.6, 0.9]
    with pytest.warns(UserWarning, match="voiced"):
        y, _ = prep_audio(x, 16000, target_fs=None, add_tiny_noise=False, peak="voiced", verbose=True)
    ref, _ = prep_audio(x, 16000, target_fs=None, add_tiny_noise=False, peak="absolute")
    np.testing.assert_allclose(y, ref)


def test_peak_voiced_short_audio_falls_back_with_a_warning():
    x = np.random.default_rng(0).standard_normal(1600)   # 0.1 s
    with pytest.warns(UserWarning, match="voiced"):
        y, _ = prep_audio(x, 16000, target_fs=None, peak="voiced", verbose=True)
    assert np.max(np.abs(y)) == pytest.approx(DEFAULT_PEAK)


@pytest.mark.parametrize("scale", [None, False])
def test_peak_voiced_is_ignored_when_not_scaling(scale):
    x, fs, _, _ = _speech_with_artifact('click')
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = prep_audio(x, fs, target_fs=None, scale=scale, add_tiny_noise=False, peak="voiced")
    np.testing.assert_allclose(y, x)


def test_peak_must_be_absolute_or_voiced():
    with pytest.raises(ValueError, match="peak"):
        prep_audio(np.ones(100), 16000, peak="loudest")


def test_peak_voiced_silence_is_not_nan():
    y, _ = prep_audio(np.zeros(16000), 16000, target_fs=None, add_tiny_noise=False, peak="voiced")
    assert not np.any(np.isnan(y))


def test_peak_voiced_is_the_default():
    x, fs, _, _ = _speech_with_artifact('click')
    a, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False)
    b, _ = prep_audio(x, fs, target_fs=None, add_tiny_noise=False, peak="voiced")
    np.testing.assert_allclose(a, b)


def test_the_voiced_peak_search_does_not_use_up_random_numbers():
    x, fs, _, _ = _speech_with_artifact('click')   # sf3_cln has exact zeros, which get random noise
    np.random.seed(0)
    prep_audio(x, fs, target_fs=16000, add_tiny_noise=False)
    after = np.random.rand()
    np.random.seed(0)
    assert np.random.rand() == after


def test_peak_voiced_falls_back_silently_unless_verbose():
    x = np.random.default_rng(0).standard_normal(1600)   # 0.1 s
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = prep_audio(x, 16000, target_fs=None)
    assert np.max(np.abs(y)) == pytest.approx(DEFAULT_PEAK)
