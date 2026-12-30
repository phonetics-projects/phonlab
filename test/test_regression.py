"""Golden-output regression tests.

Each case runs a phonlab function on a short, fixed clip of bundled example
audio and compares the result to a stored snapshot in ``test/golden/``.  A
failure means the function's output changed.  If the change is intended,
regenerate the snapshots and review the diff:

    python -m pytest test/test_regression.py --update-golden
"""
import random
import warnings

import numpy as np
import pandas as pd
import pytest
import re

pytestmark = pytest.mark.filterwarnings("ignore:track_formants:FutureWarning")  # deprecated, still tested

import phonlab as phon
from pathlib import Path

warnings.filterwarnings("ignore")

AUDIO = Path(phon.__file__).parent / "data" / "example_audio"
GOLDEN = Path(__file__).parent / "golden"
# The golden files are written on one machine and checked on others (e.g. the Linux CI runners), where
# FFT, BLAS and float32 arithmetic differ slightly.  CI saw relative differences of about 1e-4 in
# sine_synth, compute_cepstrogram, nasality and TVLP_formants, so allow 10x that.
RTOL, ATOL = 1e-3, 1e-6
# Cases that need a looser (rtol, atol) than the default, for values that are near zero or are sensitive to
# rounding.  The differences that CI saw are in parentheses.  A "name.key" entry applies to one output of a case.
TOLERANCES = {
    # SciPy 1.18 rounds the float32 FFTs differently from earlier versions, and does not run on Python 3.11
    "compute_cepstrogram.r.2": (RTOL, 0.25),  # dB values of the cepstrum (0.12 dB)
    "CPP.r.cpp": (RTOL, 0.05),                # peak prominence (0.018)
    "sine_synth": (RTOL, 5e-5),       # waveform samples near zero (1.3e-5)
    "cepstral_smooth": (RTOL, 2e-5),  # cepstral values near zero (3.8e-6)
    "RLPC_formants": (RTOL, 1e-3),    # LPC coefficients after the iterative reweighting (2.6e-4)
    # TVLP bandwidths can be near 0 Hz (a pole almost on the unit circle), where rtol allows nothing (4.8e-3 Hz)
    **{f"TVLP_formants.r.BW{i}": (RTOL, 0.05) for i in range(1, 5)},
}
MAX_STORED = 2000
SR_NYQ = 6000  # Nyquist frequency of the 12 kHz formant analyses


def _clip(name="sf3_cln.wav", dur=1.0, chansel=(0,)):
    x, fs = phon.loadsig(str(AUDIO / name), chansel=list(chansel), duration=dur)
    return x, fs


def flatten(obj, prefix="r"):
    """Flatten a function result into {key: ndarray} for saving/comparing."""
    out = {}
    if isinstance(obj, pd.DataFrame):
        for c in obj.columns:
            out[f"{prefix}.{c}"] = obj[c].to_numpy()
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}"))
    elif isinstance(obj, (tuple, list)) and not (
        obj and all(isinstance(i, (int, float, np.floating)) for i in obj)
    ):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}.{i}"))
    else:
        a = np.asarray(obj)
        if a.size > MAX_STORED:  # keep golden files small: store a strided sample
            out[f"{prefix}#shape"] = np.array(a.shape)
            a = a.ravel()[:: -(-a.size // MAX_STORED)]
        out[prefix] = a
    return out


def _fricative(x, fs):
    r = phon.fricative(x, fs, 0.3)
    return list(r)


def _tandem_fric(x, fs):
    r = phon.tandem_fric(x, fs, 0.3)
    return list(r)


def _cases():
    np.random.seed(1234)  # f0df and resid below are made here, with prep_audio()'s random noise in zero samples
    x, fs = _clip()
    xs, _ = _clip(dur=0.4)  # shorter clip for the slow trackers
    xl, fsl = phon.loadsig(str(Path(__file__).parent / "s1202a.wav"),
                           chansel=[0], duration=8.0)  # rhythm needs >4 s
    bands = phon.shannon_bands(4)
    f0df = phon.get_f0(x, fs)
    resid, rfs = phon.lpcresidual(x, fs)
    return {
        "CPP": lambda: phon.CPP(x, fs),
        "compute_cepstrogram": lambda: phon.compute_cepstrogram(x, fs),
        "cepstral_smooth": lambda: phon.cepstral_smooth(x, fs),
        "DPPT_formants": lambda: phon.DPPT_formants(x, fs),
        "HNR": lambda: phon.HNR(x, fs),
        "RLPC_formants": lambda: phon.RLPC_formants(x, fs),
        "TVLP_formants": lambda: phon.TVLP_formants(xs, fs),
        "choose_order": lambda: phon.choose_order(x, fs),
        "amplitude_envelope": lambda: phon.amplitude_envelope(x, fs),
        "burst": lambda: phon.burst(x, fs, 0.1, 0.2),
        "fricative": lambda: _fricative(x, fs),
        "tandem_fric": lambda: _tandem_fric(x, fs),
        "gci": lambda: phon.gci(x, fs),
        "get_f0": lambda: phon.get_f0(x, fs),
        "get_f0_acd": lambda: phon.get_f0_acd(x, fs),
        "get_f0_shs": lambda: phon.get_f0_shs(x, fs),
        "get_f0_srh": lambda: phon.get_f0_srh(x, fs),
        "get_rms": lambda: phon.get_rms(x, fs),
        "h2h1": lambda: phon.h2h1(resid, rfs, f0df),
        "lpcresidual": lambda: phon.lpcresidual(x, fs),
        "get_rhythm_spectrum": lambda: phon.get_rhythm_spectrum(xl, fsl),
        "rhythmogram": lambda: phon.rhythmogram(xl, fsl),
        "compute_sgram": lambda: phon.compute_sgram(x, fs, 0.005),
        "compute_mel_sgram": lambda: phon.compute_mel_sgram(x, fs),
        "nasality": lambda: phon.nasality(x, fs),
        "track_formants_lpc": lambda: phon.track_formants(x, fs, verbose=False),
        "track_formants_ifc_fast": lambda: phon.track_formants(
            xs, fs, method="ifc_fast", verbose=False),
        "track_formants_ifc": lambda: phon.track_formants(
            x, fs, method="ifc", verbose=False),
        "prep_audio": lambda: phon.prep_audio(x, fs),
        "peak_rms": lambda: phon.peak_rms(x),
        "sigcor_noise": lambda: phon.sigcor_noise(x, fs),
        "vocode": lambda: phon.vocode(x, fs, bands, target_fs=16000),
        "third_octave_bands": lambda: phon.third_octave_bands(),
        "shannon_bands": lambda: phon.shannon_bands(),
        "sine_synth": lambda: phon.sine_synth(
            phon.track_formants(x, fs, verbose=False),x,fs),
        "test_signal_sine": lambda: phon.test_signal("sine"),
        "smoothn": lambda: phon.smoothn(
            np.sin(np.linspace(0, 6, 60))
            + np.random.RandomState(0).randn(60) * 0.1),
        "freq_scales": lambda: (
            phon.Hz_to_mel(np.array([100., 1000, 5000])),
            phon.mel_to_Hz(np.array([100., 1000, 2000])),
            phon.hz2bark(np.array([100., 1000, 5000])),
            phon.bark2hz(np.array([1., 8, 20])),
        ),
        "tg_to_df": lambda: phon.tg_to_df(str(AUDIO / "im_twelve.TextGrid")),
    }


CASES = None


def _get_cases():
    global CASES
    if CASES is None:
        CASES = _cases()
    return CASES


@pytest.mark.parametrize("name", [
    "CPP", "compute_cepstrogram", "cepstral_smooth", "DPPT_formants", "HNR",
    "RLPC_formants", "TVLP_formants", "choose_order", "amplitude_envelope",
    "burst", "fricative", "tandem_fric", "gci", "get_f0", "get_f0_acd",
    "get_f0_shs", "get_f0_srh", "get_rms", "h2h1", "lpcresidual",
    "get_rhythm_spectrum", "rhythmogram", "compute_sgram",
    "compute_mel_sgram", "nasality", "track_formants_lpc",
    "track_formants_ifc_fast", "track_formants_ifc", "prep_audio", "peak_rms",
    "sigcor_noise", "vocode", "third_octave_bands", "shannon_bands",
    "sine_synth", "test_signal_sine", "smoothn", "freq_scales", "tg_to_df",
])
def test_golden(name, request):
    cases = _get_cases()   # (built on the first call, which calls some of the functions) before the random generators are seeded,
    np.random.seed(1234)   # so that the first test to run is not different from the others
    random.seed(1234)
    result = flatten(cases[name]())
    path = GOLDEN / f"{name}.npz"

    if request.config.getoption("--update-golden"):
        GOLDEN.mkdir(exist_ok=True)
        np.savez_compressed(path, **result)
        pytest.skip(f"golden file for {name} updated")

    assert path.exists(), (
        f"no golden file for {name}; run with --update-golden to create it")
    with np.load(path, allow_pickle=True) as g:
        expected = {k: g[k] for k in g.files}

    assert set(result) == set(expected), "output structure changed"
    for k, exp in expected.items():
        rtol, atol = TOLERANCES.get(f"{name}.{k}", TOLERANCES.get(name, (RTOL, ATOL)))
        got = result[k]
        assert got.shape == exp.shape, f"{k}: shape {got.shape} != {exp.shape}"
        if exp.dtype.kind in "fiu" and got.dtype.kind in "fiu":
            np.testing.assert_allclose(
                got.astype(float), exp.astype(float), rtol=rtol, atol=atol,
                equal_nan=True, err_msg=k)
        else:
            assert (got == exp).all(), f"{k} differs"


def test_ifc_formants_matches_track_formants_golden():
    """IFC_formants() must reproduce the formants stored for track_formants(method='ifc')
    (same clip, same frames); its output has no rms/f0/c columns."""
    x, fs = _clip()
    df = phon.IFC_formants(x, fs, preemph=1.0, verbose=False)  # the preemphasis track_formants() uses
    assert list(df.columns) == ["sec", "F1", "F2", "F3", "F4"]
    with np.load(GOLDEN / "track_formants_ifc.npz", allow_pickle=True) as g:
        for c in df.columns:
            exp = g[f"r.{c}"]
            assert df[c].shape == exp.shape, f"{c}: shape {df[c].shape} != {exp.shape}"
            np.testing.assert_allclose(df[c].to_numpy(), exp, rtol=RTOL, atol=ATOL,
                                       err_msg=c)


def test_lpc_formants_matches_track_formants_golden(monkeypatch):
    """LPC_formants() must reproduce the formants stored for track_formants() with its default
    LPC method (same clip, same frames, which needs the parameters that
    track_formants() uses: preemphasis 1.0, 20 ms Hamming windowed frames); its output has no rms/f0/c columns.

    track_formants() counted real roots of the LPC polynomial as formants at 0 Hz or fs/2
    (6000 Hz); LPC_formants() does not.  Frames where the stored snapshot has such a formant
    are compared only for having none in the new output."""
    import scipy.signal
    from phonlab.acoustic import lpc_formant
    monkeypatch.setattr(lpc_formant, "_analysis_window",
                        lambda n, fs, l: scipy.signal.windows.hamming(n))  # the window track_formants() uses
    x, fs = _clip()
    df = phon.LPC_formants(x, fs, preemph=1.0, length=0.02, verbose=False)
    with np.load(GOLDEN / "track_formants_lpc.npz", allow_pickle=True) as g:
        fcols = sorted((c[2:] for c in g.files if re.fullmatch(r"r\.F\d+", c)), key=lambda c: int(c[1:]))
        assert list(df.columns) == ["sec"] + fcols + [f"BW{i}" for i in range(1, len(fcols)+1)]
        np.testing.assert_allclose(df["sec"].to_numpy(), g["r.sec"], rtol=RTOL, atol=ATOL)
        old = np.column_stack([g[f"r.{c}"] for c in fcols])
        new = df[fcols].to_numpy()
    real_root = ((old <= 1) | (old >= SR_NYQ - 1)).any(axis=1)  # a real root counted as a formant
    assert real_root.sum() < 0.1 * len(df)
    np.testing.assert_allclose(new[~real_root], old[~real_root], rtol=RTOL, atol=ATOL,
                               equal_nan=True)
    assert not ((new <= 1) | (new >= SR_NYQ - 1)).any()
