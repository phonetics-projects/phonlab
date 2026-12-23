"""The step (``step``) and window length (``length``) parameters have the same names in every function.

The pre-emphasis factor is always ``preemph``.

The older names (``s``, ``l``, ``w``, ``hop_dur``, ``step_sec``, ``step_size``, ``frame_duration_sec``, ``pre`` and
``preemphasis``) were removed in 0.3.0.
"""
import importlib.resources as res
import inspect
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import phonlab as phon  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

OLD_NAMES = {"s", "l", "w", "hop_dur", "step_sec", "step_size", "frame_duration_sec", "pre", "preemphasis"}
# s is not a step in these functions: it is the smoothing parameter
SMOOTHERS = {"smooth1d", "smoothn"}


@pytest.fixture(scope="module")
def audio():
    path = res.files("phonlab") / "data" / "example_audio" / "sf3_cln.wav"
    x, fs = phon.loadsig(path, chansel=[0])
    return x[: int(1.2 * fs)], fs


def _run(func, *args, **kwargs):
    """Call `func` with the random number generator in the same state every time.

    prep_audio() puts a tiny amount of random noise in any silent (exactly zero) samples, so two
    calls would otherwise differ slightly.
    """
    np.random.seed(0)
    return func(*args, **kwargs)


def _arrays(result):
    """Flatten a function result into a list of numpy arrays, for comparison."""
    if hasattr(result, "to_numpy"):
        return [result.to_numpy()]
    if isinstance(result, tuple):
        return [a for r in result for a in _arrays(r)]
    return [np.asarray(result)]


def _same(a, b):
    a, b = _arrays(a), _arrays(b)
    return len(a) == len(b) and all(
        x.shape == y.shape and np.allclose(x.astype(float), y.astype(float), equal_nan=True)
        for x, y in zip(a, b))


# ---- no function uses the old names (the deprecated names are accepted only by the decorator) ----

def test_signatures_use_the_new_names():
    for name in phon.__all__:
        obj = getattr(phon, name)
        if name in SMOOTHERS or not callable(obj):
            continue
        params = set(inspect.signature(obj).parameters)
        assert not (params & OLD_NAMES), f"{name}() still has parameter(s) {sorted(params & OLD_NAMES)}"


STEP_FUNCTIONS = ["CPP", "DPPT_formants", "HNR", "LPC_formants", "RLPC_formants", "TVLP_formants", "VAD",
                  "cepstral_smooth", "compute_cepstrogram", "compute_mel_sgram", "compute_mt_sgram",
                  "compute_sgram", "egg_to_oq", "get_f0", "get_f0_acd", "get_f0_shs", "get_f0_srh",
                  "get_rms", "lpcresidual", "nasality", "nasalance", "tandem_fric", "Audspec", "mfcc"]
LENGTH_FUNCTIONS = ["CPP", "DPPT_formants", "HNR", "IFC_formants", "LPC_formants", "RLPC_formants", "TVLP_formants",
                    "cepstral_smooth", "choose_order", "compute_cepstrogram", "compute_mt_sgram",
                    "compute_sgram", "fricative", "get_f0_acd", "get_f0_shs", "get_f0_srh", "get_rms",
                    "lpcresidual", "nasality", "tandem_fric", "mfcc"]


@pytest.mark.parametrize("name", STEP_FUNCTIONS)
def test_step_parameter_name(name):
    obj = getattr(phon, name)
    func = obj.__init__ if inspect.isclass(obj) else obj
    assert "step" in inspect.signature(func).parameters


@pytest.mark.parametrize("name", LENGTH_FUNCTIONS)
def test_length_parameter_name(name):
    assert "length" in inspect.signature(getattr(phon, name)).parameters


# ---- the old names still work, with a warning ----

# (function, keyword arguments with the new names, the same with the old names)


# ---- the pre-emphasis factor is always `preemph` ----

PREEMPH_FUNCTIONS = ["DPPT_formants", "IFC_formants", "LPC_formants", "RLPC_formants", "TVLP_formants",
                     "cepstral_smooth", "mfcc", "nasality", "prep_audio", "sgram", "track_formants"]


@pytest.mark.parametrize("name", PREEMPH_FUNCTIONS)
def test_preemph_parameter_name(name):
    assert "preemph" in inspect.signature(getattr(phon, name)).parameters


def test_the_new_names_do_not_warn(audio):
    x, fs = audio
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        phon.get_f0(x, fs, step=0.01)
        phon.LPC_formants(x, fs, step=0.01, length=0.03)


def test_smooth1d_s_is_not_renamed(audio):
    """`s` is the smoothing parameter in the smoothers, not a step."""
    y = np.cumsum(np.random.default_rng(1).normal(size=200))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        phon.smooth1d(y, s=5)
        phon.smoothn(y, s=5)


# ---- sgram() takes the same step and length for every type ----

TYPES = ["fft", "multitaper", "cepstral", "lpc", "mel", "bark"]


def _frames(x, fs, **kwargs):
    plt.figure()
    np.random.seed(0)
    ax, f, ts, Sxx = phon.sgram(x, fs, **kwargs)
    plt.close("all")
    return ts


@pytest.mark.parametrize("type", TYPES)
def test_sgram_step(audio, type):
    x, fs = audio
    ts = _frames(x, fs, type=type, step=0.02)
    assert np.diff(ts).mean() == pytest.approx(0.02, rel=0.02)


@pytest.mark.parametrize("type", ["fft", "multitaper", "cepstral", "lpc"])
def test_sgram_length(audio, type):
    x, fs = audio
    _frames(x, fs, type=type, length=0.03, step=0.01)


@pytest.mark.parametrize("type", ["mel", "bark"])
def test_sgram_length_is_an_error_for_mel_and_bark(audio, type):
    x, fs = audio
    with pytest.raises(ValueError, match="length"):
        _frames(x, fs, type=type, length=0.03)


@pytest.mark.parametrize("type", TYPES)
@pytest.mark.parametrize("step", [0, -0.01])
def test_sgram_step_must_be_positive(audio, type, step):
    x, fs = audio
    with pytest.raises(ValueError, match="step"):
        _frames(x, fs, type=type, step=step)


def test_get_f0_srh_does_not_change_its_f0_range(audio):
    x, fs = audio
    f0_range = [60, 400]
    phon.get_f0_srh(x, fs, f0_range=f0_range)
    assert f0_range == [60, 400]
    assert inspect.signature(phon.get_f0_srh).parameters["f0_range"].default == [60, 400]
