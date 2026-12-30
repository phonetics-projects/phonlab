"""Tests against known analytic answers and invariants (not snapshots)."""
import warnings

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:track_formants:FutureWarning")  # deprecated, still tested

import phonlab as phon
from pathlib import Path

warnings.filterwarnings("ignore")
AUDIO = Path(phon.__file__).parent / "data" / "example_audio"


# --- signal / scale utilities -------------------------------------------

def test_freq_scale_roundtrips():
    f = np.array([50.0, 300.0, 1000.0, 4000.0, 8000.0])
    np.testing.assert_allclose(phon.mel_to_Hz(phon.Hz_to_mel(f)), f, rtol=1e-6)
    np.testing.assert_allclose(phon.bark2hz(phon.hz2bark(f)), f, rtol=1e-3)


def test_freq_scales_monotonic():
    f = np.linspace(20, 8000, 50)
    assert (np.diff(phon.Hz_to_mel(f)) > 0).all()
    assert (np.diff(phon.hz2bark(f)) > 0).all()


def test_test_signal_sine_frequency():
    x = phon.test_signal("sine", fs=10000, dur=0.5, freq=500)
    spec = np.abs(np.fft.rfft(x))
    assert np.fft.rfftfreq(len(x), 1 / 10000)[spec.argmax()] == pytest.approx(500, abs=3)


def test_peak_rms_scales_with_amplitude():
    x = phon.test_signal("sine", fs=10000, dur=1.0, freq=500, amp=0.5)
    assert phon.peak_rms(2 * x) == pytest.approx(2 * phon.peak_rms(x), rel=1e-4)


def test_loadsig_shapes_and_rate():
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0])
    assert fs == 16000 and x.ndim == 1
    x2, fs2 = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], fs=8000)
    assert fs2 == 8000 and len(x2) == pytest.approx(len(x) / 2, abs=2)
    xd, _ = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=0.5)
    assert len(xd) == 8000


def test_loadsig_stereo_channels():
    left, right, fs = phon.loadsig(str(AUDIO / "stereo.wav"))
    assert left.shape == right.shape and fs == 48000
    one, fs1 = phon.loadsig(str(AUDIO / "stereo.wav"), chansel=[1])
    np.testing.assert_allclose(one, right)


def test_channels_are_duplicates():
    x = np.random.RandomState(0).randn(1000)
    assert phon.channels_are_duplicates(x, x.copy())
    assert not phon.channels_are_duplicates(x, np.random.RandomState(1).randn(1000))


def test_prep_audio_resamples_and_is_finite():
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0])
    y, fs2 = phon.prep_audio(x, fs, target_fs=32000)
    assert fs2 == 32000
    assert len(y) == pytest.approx(len(x) * 2, abs=4)
    assert np.isfinite(y).all()


def test_prep_audio_silence_has_no_nan():
    y, _ = phon.prep_audio(np.zeros(16000, dtype=np.float32), 16000)
    assert np.isfinite(y).all()


def test_add_noise_snr():
    x = phon.test_signal("sine", fs=16000, dur=1.0, freq=300, amp=0.5)
    y, fs = phon.add_noise(x, 16000, noise_type="white", snr=10)
    assert fs == 16000
    assert phon.peak_rms(y) != phon.peak_rms(x)  # noise was actually added
    assert np.isfinite(y).all()


def test_smoothn_reduces_noise():
    t = np.linspace(0, 6, 200)
    clean = np.sin(t)
    noisy = clean + np.random.RandomState(0).randn(200) * 0.2
    z = phon.smoothn(noisy)[0]
    assert np.abs(z - clean).mean() < np.abs(noisy - clean).mean()


# --- acoustic measures on synthetic input -------------------------------

def _vowelish(f0=120, fs=16000, dur=1.0):
    """A pulse train through two resonators: known f0, crude formants."""
    import scipy.signal as sig
    n = int(fs * dur)
    src = np.zeros(n)
    src[:: int(fs / f0)] = 1.0
    y = src
    for f, bw in [(700, 80), (1200, 90), (2600, 120), (3400, 150)]:
        r = np.exp(-np.pi * bw / fs)
        th = 2 * np.pi * f / fs
        y = sig.lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    return (y / np.abs(y).max() * 0.5).astype(np.float32), fs


def _harmonic(f0=120, fs=16000, dur=1.0):
    """Harmonics with 1/k amplitudes: a simple periodic voice-like source."""
    t = np.arange(int(fs * dur)) / fs
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, int(4000 // f0)))
    return (y / np.abs(y).max() * 0.5).astype(np.float32), fs


@pytest.mark.parametrize("fn", ["get_f0", "get_f0_acd", "get_f0_shs"])
def test_f0_trackers_find_known_f0(fn):
    x, fs = _harmonic(f0=120)
    df = getattr(phon, fn)(x, fs)
    f0 = df["f0"].dropna()
    f0 = f0[f0 > 0]
    assert len(f0) > 20
    assert np.median(f0) == pytest.approx(120, rel=0.05)


def test_formant_trackers_find_known_formants():
    x, fs = _vowelish(f0=120)
    df = phon.track_formants(x, fs, verbose=False)
    mid = df.iloc[len(df) // 4: -len(df) // 4]
    assert mid["F1"].median() == pytest.approx(700, rel=0.1)
    assert mid["F2"].median() == pytest.approx(1200, rel=0.1)


def test_track_formants_is_deprecated():
    x, fs = _vowelish()
    with pytest.warns(FutureWarning, match=r"removed in phonlab 0\.4\.0\. Use IFC_formants\(\), LPC_formants\(\) or RLPC_formants\(\)"):
        phon.track_formants(x, fs, verbose=False)


def test_track_formants_rejects_unknown_method():
    x, fs = _vowelish()
    with pytest.raises(ValueError, match="unknown method 'rlpc'"):
        phon.track_formants(x, fs, method="rlpc", verbose=False)


def test_get_rms_columns_and_length():
    x, fs = _vowelish()
    df = phon.get_rms(x, fs, step=0.005)
    assert "rms" in df.columns and 150 < len(df) <= 200
    louder = phon.get_rms(x * 2, fs, step=0.005)["rms"]
    assert (louder - df["rms"]).mean() == pytest.approx(6.02, abs=0.1)  # dB


def test_cpp_higher_for_periodic_than_noise():
    x, fs = _vowelish(f0=120)
    noise = np.random.RandomState(0).randn(len(x)).astype(np.float32) * 0.1
    assert phon.CPP(x, fs)["cpp"].median() > phon.CPP(noise, fs)["cpp"].median()


def test_hnr_higher_for_periodic_than_noise():
    x, fs = _vowelish(f0=120)
    noise = np.random.RandomState(0).randn(len(x)).astype(np.float32) * 0.1
    col = "hnr_500"
    assert phon.HNR(x, fs)[col].median() > phon.HNR(noise, fs)[col].median()


def test_amplitude_envelope_follows_gating():
    fs = 22050
    x = np.random.RandomState(0).randn(fs)
    x[: fs // 2] *= 0.01
    env, efs = phon.amplitude_envelope(x, fs)
    assert env[int(efs * 0.75)] > 10 * env[int(efs * 0.25)]


# --- textgrid / dataframe utilities -------------------------------------

def test_tg_tiernames_matches_tg_to_df():
    tg = str(AUDIO / "im_twelve.TextGrid")
    names = phon.tg_tiernames(tg)
    dfs = phon.tg_to_df(tg)
    assert len(names) == len(dfs) == 3


def test_tg_roundtrip(tmp_path):
    words, phones, _ = phon.tg_to_df(str(AUDIO / "im_twelve.TextGrid"))
    out = tmp_path / "out.TextGrid"
    phon.df_to_tg([words, phones], tiercols=["word", "phone"],
                  ts=["t1", "t2"], outfile=str(out))
    w2, p2 = phon.tg_to_df(str(out))
    for a, b, col in [(words, w2, "word"), (phones, p2, "phone")]:
        assert list(a[col]) == list(b[col])
        np.testing.assert_allclose(a["t1"], b["t1"], atol=1e-6)
        np.testing.assert_allclose(a["t2"], b["t2"], atol=1e-6)


def test_add_context():
    df = pd.DataFrame({"ph": list("abcd")})
    out = phon.add_context(df, "ph", 1, 1)
    assert list(out["prev_ph1"]) == ["", "a", "b", "c"]
    assert list(out["next_ph1"]) == ["b", "c", "d", ""]


def test_explode_intervals_covers_span():
    divs = pd.DataFrame({"t1": [0.0, 1.0], "t2": [1.0, 2.0]})
    out = phon.explode_intervals([0.25, 0.5], ts=["t1", "t2"], df=divs)
    np.testing.assert_allclose(out["obs_t"].astype(float), [0.25, 0.5, 1.25, 1.5])


def test_merge_tiers_assigns_inner_to_outer():
    outer = pd.DataFrame({"t1": [0.0, 1.0], "t2": [1.0, 2.0], "w": ["x", "y"]})
    inner = pd.DataFrame({"t1": [0.1, 1.1, 1.5], "t2": [0.9, 1.4, 1.9],
                          "p": ["a", "b", "c"]})
    m = phon.merge_tiers(inner, outer, suffixes=["_p", "_w"])
    assert len(m) == 3
    assert list(m["w"]) == ["x", "y", "y"]


def test_interpolate_measures_linear():
    meas = pd.DataFrame({"sec": np.linspace(0, 1, 101)})
    meas["v"] = meas["sec"] * 3
    r = phon.interpolate_measures(meas, "sec", interp_ts=np.array([0.25, 0.5]))
    np.testing.assert_allclose(r["v"], [0.75, 1.5], atol=1e-9)


def test_ifc_formants_rejects_unknown_speaker():
    x, fs = _vowelish()
    with pytest.raises(ValueError, match="unknown speaker 3"):
        phon.IFC_formants(x, fs, speaker=3, verbose=False)


def test_ifc_formants_serial_matches_parallel():
    x, fs = _vowelish()
    a = phon.IFC_formants(x, fs, parallel=True, verbose=False)
    b = phon.IFC_formants(x, fs, parallel=False, verbose=False)
    assert list(a.columns) == ["sec", "F1", "F2", "F3", "F4"]
    pd.testing.assert_frame_equal(a, b)


def test_ifc_formants_too_short_audio_gives_empty_frame():
    df = phon.IFC_formants(np.random.RandomState(0).randn(100), 16000, verbose=False)
    assert len(df) == 0 and list(df.columns) == ["sec", "F1", "F2", "F3", "F4"]


def test_lpc_formants_finds_known_formants():
    x, fs = _vowelish(f0=120)
    df = phon.LPC_formants(x, fs, verbose=False)
    mid = df.iloc[len(df) // 4: -len(df) // 4]
    assert mid["F1"].median() == pytest.approx(700, rel=0.1)
    assert mid["F2"].median() == pytest.approx(1200, rel=0.1)


def test_lpc_formants_columns_follow_order():
    x, fs = _vowelish()
    df = phon.LPC_formants(x, fs, order=12, verbose=False)
    assert list(df.columns) == ["sec"] + [f"F{i}" for i in range(1, 6)] + [f"BW{i}" for i in range(1, 6)]


def test_lpc_formants_bandwidths_of_known_resonances():
    x, fs = _vowelish(f0=120)  # resonators with bandwidths 80 and 90 Hz at 700 and 1200 Hz
    df = phon.LPC_formants(x, fs, verbose=False)
    mid = df.iloc[len(df) // 4: -len(df) // 4]
    assert (mid[["BW1", "BW2", "BW3", "BW4"]] > 0).all().all()
    assert mid["BW1"].median() < 300 and mid["BW2"].median() < 300


def test_lpc_formants_too_short_audio_raises():
    with pytest.raises(ValueError, match="shorter than one"):
        phon.LPC_formants(np.random.RandomState(0).randn(100), 16000, order=12, verbose=False)


def test_lpc_formants_max_bw_rejects_wide_resonances():
    x, fs = _vowelish()  # resonators with bandwidths of 80-150 Hz
    wide = phon.LPC_formants(x, fs, order=12, max_bw=800, verbose=False)
    narrow = phon.LPC_formants(x, fs, order=12, max_bw=60, verbose=False)
    nan_count = lambda d: d.filter(regex=r"^F\d").isna().sum().sum()
    assert nan_count(narrow) > nan_count(wide)
    # bandwidths of the accepted formants never exceed the criterion
    F, B = narrow.filter(regex=r"^F\d"), narrow.filter(like="BW")
    assert (B.to_numpy()[F.notna().to_numpy()] <= 60).all()


def test_lpc_formants_never_reports_real_roots_as_formants():
    x, fs = _vowelish()
    for order in (10, 11, 12, 14):
        F = phon.LPC_formants(x, fs, order=order, verbose=False).filter(regex=r"^F\d").to_numpy()
        assert not ((F <= 1) | (F >= 5999)).any()


def test_lpc_formants_defaults_and_frame_timing():
    x, fs = _vowelish(dur=1.0)
    df = phon.LPC_formants(x, fs, order=12, verbose=False)
    # 1 s at 12 kHz, 30 ms frames every 10 ms; sec is the midpoint of each frame
    assert len(df) == (12000 - 360)//120 + 1
    assert df["sec"].iloc[0] == pytest.approx(0.015)
    assert np.diff(df["sec"]).tolist() == pytest.approx([0.01]*(len(df)-1))
    df2 = phon.LPC_formants(x, fs, order=12, step=0.02, length=0.02, verbose=False)
    assert len(df2) == (12000 - 240)//240 + 1
    assert df2["sec"].iloc[0] == pytest.approx(0.01)


def test_lpc_formants_window_is_gaussian_and_scales_with_l():
    from phonlab.acoustic.lpc_formant import _analysis_window
    for l in (0.02, 0.03, 0.05):
        n = int(12000 * l)
        w = _analysis_window(n, 12000, l)
        assert len(w) == n
        np.testing.assert_allclose(w, w[::-1])                       # symmetric
        assert w.max() == pytest.approx(1.0, abs=1e-3)
        assert w[0] == pytest.approx(0.08, abs=0.01)                 # reaches the frame ends
        assert (w >= 0.5).mean() == pytest.approx(0.52, abs=0.02)    # about as wide as a Hamming window


def test_lpc_formants_rejects_bad_times():
    x, fs = _vowelish()
    with pytest.raises(ValueError, match="positive number of seconds"):
        phon.LPC_formants(x, fs, order=12, step=0, verbose=False)
    with pytest.raises(ValueError, match="must be positive"):
        phon.LPC_formants(x, fs, order=12, length=-0.02, verbose=False)


def test_ifc_formants_default_preemphasis_is_0_94():
    x, fs = _vowelish()
    pd.testing.assert_frame_equal(phon.IFC_formants(x, fs, verbose=False),
                                  phon.IFC_formants(x, fs, preemph=0.94, verbose=False))
    assert not phon.IFC_formants(x, fs, preemph=1.0, verbose=False).equals(
        phon.IFC_formants(x, fs, verbose=False))


def test_rlpc_formants_never_reports_real_roots_as_formants():
    x, fs = _vowelish()
    for order in (10, 11, 12, 14):
        df, A = phon.RLPC_formants(x, fs, order=order)
        F = df.filter(regex=r"^F\d").to_numpy()
        assert not ((F <= 1) | (F >= 5999)).any()


def test_rlpc_formants_has_no_window_parameter():
    x, fs = _vowelish()
    with pytest.raises(TypeError):
        phon.RLPC_formants(x, fs, window="hamming")


def test_lpc_formants_bandwidth_is_nan_where_formant_is_rejected():
    x, fs = _vowelish()
    for max_bw in (800, 60):
        df = phon.LPC_formants(x, fs, order=12, max_bw=max_bw, verbose=False)
        F, B = df.filter(regex=r"^F\d"), df.filter(like="BW")
        assert F.isna().any().any()   # something is rejected, so the test is not vacuous
        np.testing.assert_array_equal(F.isna().to_numpy(), B.isna().to_numpy())


def test_lpc_formants_keeps_audio_in_float32():
    from phonlab.acoustic import lpc_formant
    assert lpc_formant._analysis_window(360, 12000, 0.03).dtype == np.float32


def test_lpc_formants_float32_window_changes_little(monkeypatch):
    from phonlab.acoustic import lpc_formant
    x, fs = _vowelish()
    df32 = phon.LPC_formants(x, fs, order=12, verbose=False)
    w32 = lpc_formant._analysis_window
    monkeypatch.setattr(lpc_formant, "_analysis_window", lambda n, fs, l: w32(n, fs, l).astype(np.float64))
    df64 = phon.LPC_formants(x, fs, order=12, verbose=False)
    np.testing.assert_array_equal(df32.isna().to_numpy(), df64.isna().to_numpy())
    np.testing.assert_allclose(df32.to_numpy(), df64.to_numpy(), rtol=0, atol=1.0, equal_nan=True)


def test_rlpc_formants_bandwidth_is_nan_where_formant_is_rejected():
    x, fs = _vowelish()
    df, A = phon.RLPC_formants(x, fs, order=12)
    F, B = df.filter(regex=r"^F\d"), df.filter(like="BW")
    np.testing.assert_array_equal(F.isna().to_numpy(), B.isna().to_numpy())
    assert (B.to_numpy()[F.notna().to_numpy()] <= 800).all()


def test_nasality_a1h1_is_nan_where_f1_is_missing(monkeypatch):
    from phonlab.acoustic import nasality_measures as nm
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=1.0)
    ref = phon.nasality(x, fs)
    missing = [20, 21, 60]

    def rlpc_without_f1(*args, **kwargs):
        df, A = phon.RLPC_formants(*args, **kwargs)
        df.loc[missing, "F1"] = np.nan
        return df, A
    monkeypatch.setattr(nm, "RLPC_formants", rlpc_without_f1)
    out = phon.nasality(x, fs)
    assert out["a1h1"].iloc[missing].isna().all()
    keep = np.setdiff1d(np.arange(len(out)), missing)
    np.testing.assert_allclose(out["a1h1"].to_numpy()[keep], ref["a1h1"].to_numpy()[keep], equal_nan=True)
    assert not out["a1h1"].iloc[keep].isna().all()


def _prepared_example(duration=1.0):
    """example audio prepared as nasality() prepares it: 12 kHz, pre-emphasis, peak scaled again after pre-emphasis"""
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=duration)
    xp, fsp = phon.prep_audio(x, fs, target_fs=12000, scale=True, preemph=0.96)
    xp, fsp = phon.prep_audio(xp, fsp, target_fs=fsp, scale=True, preemph=0.0)
    return x, fs, xp, fsp


def test_cepstral_smooth_matches_frame_by_frame_fft_reference():
    # the batched/direct implementation must give what a plain frame-by-frame FFT liftering gives
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=0.5)
    for lift in (0.0015, 0.003):
        ts, freqE, Exx, freqS, Sxx, quef, Cxx = phon.cepstral_smooth(x, fs, tf=5000, length=0.04, lift=lift)
        xp, fsp = phon.prep_audio(x, fs, target_fs=10000, preemph=0.0, verbose=False)
        _, _, S = phon.compute_sgram(xp, fsp, 0.04, 0.005)
        nl = int(lift * fsp)
        for j in (0, S.shape[1] // 2, S.shape[1] - 1):
            c = np.fft.irfft(S[:, j].astype(float))
            e = np.concatenate((c, c[1:][::-1]))
            e[nl:-nl] = 0.
            ref = np.fft.rfft(e).real[:len(c)]
            np.testing.assert_allclose(Exx[:, j], ref, rtol=0, atol=1e-3)
            np.testing.assert_allclose(Cxx[:, j], c, rtol=0, atol=1e-3)
        assert Exx.shape == Cxx.shape == (len(quef), len(ts))
        assert freqE[0] == 0 and freqE[-1] == pytest.approx(fsp / 2, rel=1e-4)   # at k*fs/(2*nbins-1)
        assert quef[1] == pytest.approx(1000 / fsp)    # the quefrency axis is in ms, as in compute_cepstrogram()


def test_cepstral_smooth_rejects_unusable_lift():
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=0.3)
    with pytest.raises(ValueError, match="lift"):
        phon.cepstral_smooth(x, fs, lift=0.0)


def test_nasality_band_limited_sd_matches_full_spectrum_computation():
    # SD is computed only at frequencies in the analysis band; compare with the full-spectrum calculation
    x, fs, xp, fsp = _prepared_example()
    df = phon.nasality(x, fs)
    t, freq, Exx, freqS, Sxx, _, _ = phon.cepstral_smooth(xp, fsp, step=0.005, length=0.03, tf=6000, preemph=0.0, lift=0.002)
    fmt, A = phon.RLPC_formants(xp, fsp, step=0.005, length=0.03, tf=6000, preemph=0.0, order=-1)
    Lxx = -20 * np.log10(np.abs(np.fft.rfft(A, n=Exx.shape[0] * 2 - 1)).T)   # constant gain terms drop out of SD
    lo, hi = np.argmin(abs(freq - 100)), np.argmin(abs(freq - 1200))
    L, E = Lxx[lo:hi], Exx[lo:hi]
    sd_full = np.sqrt(np.mean(((L - L.mean(0)) - (E - E.mean(0))) ** 2, axis=0))
    err = np.abs(df["SD"].to_numpy() - sd_full)
    assert np.nanmax(err) < 0.1      # the band edges differ by less than 1 Hz
    assert np.nanmean(err) < 0.01


def test_nasality_diagnostic_plot_is_consistent_with_the_measurements():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, fs, xp, fsp = _prepared_example()
    st = 0.5
    plt.close("all")
    df = phon.nasality(x, fs, slice_time=st)
    idx = int(np.argmin(abs(df["sec"].to_numpy() - st)))
    lines = plt.gcf().axes[0].lines
    assert len(lines) == 7                       # LPC, smoothed and narrow-band spectra, h1, a1, two band edges
    (fL, L), (fE, E), (fS, S) = [(np.asarray(l.get_xdata()), np.asarray(l.get_ydata())) for l in lines[:3]]
    # the smoothed spectrum and the LPC spectrum, compared in the band as SD does, give the SD that was measured
    band = (fE >= 100) & (fE < 1200)
    sd_plot = np.sqrt(np.mean(((L[band] - L[band].mean()) - (E[band] - E[band].mean())) ** 2))
    assert sd_plot == pytest.approx(df["SD"].iloc[idx], abs=0.1)
    # the narrow-band spectrum is the one nasality() analyzed, on the same amplitude scale as the LPC spectrum
    _, _, Sfull = phon.compute_sgram(xp, fsp, 0.03, 0.005)
    np.testing.assert_allclose(S, Sfull[:, idx], rtol=0, atol=0.05)  # dB; SciPy 1.18 differs by 0.025
    plt.close("all")


def test_nasality_index_is_minus_the_mean_of_z_scored_sd_and_a1h1():
    # lower SD and lower a1h1 both go with more nasality, so the index must fall when either one rises
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=1.0)
    ref = {"SD": (3.0, 2.0), "a1h1": (10.0, 4.0)}
    df = phon.nasality(x, fs, calibration="fixed", index_smoothing=0, reference=ref)
    a1h1 = df["a1h1"].interpolate(limit_direction="both").to_numpy()
    expected = -((df["SD"].to_numpy() - 3.0) / 2.0 + (a1h1 - 10.0) / 4.0) / 2
    np.testing.assert_allclose(df["nas_index"].to_numpy(), expected, rtol=1e-6, atol=1e-6)


def test_nasality_recording_calibration_is_z_scored_over_voiced_frames():
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0], duration=1.5)
    df = phon.nasality(x, fs, calibration="recording")
    voiced = (df["probv"] > 0.5).to_numpy()
    assert voiced.sum() > 10
    assert df["nas_index"][~voiced].isna().all()
    assert df["nas_index"][voiced].notna().all()


def _write_stereo(path, fs=16000, dur=1.0):
    """left channel loud in the first half and quiet in the second half, right channel the opposite"""
    from scipy.io import wavfile
    t = np.arange(int(fs * dur)) / fs
    tone = np.sin(2 * np.pi * 500 * t) + 0.5 * np.sin(2 * np.pi * 900 * t)
    first = (t < dur / 2).astype(float)
    left = tone * (0.9 * first + 0.09 * (1 - first))
    right = tone * (0.09 * first + 0.9 * (1 - first))
    wavfile.write(str(path), fs, np.stack([left, right], axis=1).astype(np.float32))


def test_nasalance_sign_follows_the_nasal_channel(tmp_path):
    # each channel is scaled to the same peak, so what matters is the change in relative level over time
    f = tmp_path / "stereo.wav"
    _write_stereo(f)
    left = phon.nasalance(str(f), nasal_channel="left")
    right = phon.nasalance(str(f), nasal_channel="right")
    assert list(left.columns) == ["sec", "nasalance"]
    first, second = (left["sec"] < 0.4).to_numpy(), (left["sec"] > 0.6).to_numpy()
    assert left["nasalance"][first].median() > 0.5 and left["nasalance"][second].median() < -0.5
    # naming the other channel as the nasal one flips the sign
    np.testing.assert_allclose(right["nasalance"].to_numpy(), -left["nasalance"].to_numpy(), atol=1e-6)


def test_nasalance_requires_a_stereo_file(tmp_path):
    from scipy.io import wavfile
    mono = tmp_path / "m.wav"
    wavfile.write(str(mono), 16000, np.zeros(16000, dtype=np.float32) + 0.1)
    with pytest.raises(ValueError, match="stereo"):
        phon.nasalance(str(mono))


def test_ifc_formants_float32_matches_float64():
    from phonlab.acoustic import ifc_formant
    from phonlab.utils.prep_audio_ import prep_audio
    x, fs = phon.loadsig(str(AUDIO / "sf3_cln.wav"), chansel=[0])
    y, fs = prep_audio(x, fs, target_fs=12000, preemph=0.94, verbose=False)
    assert y.dtype == np.float32
    speaker = ifc_formant.resolve_speaker_params(1)
    _, r32 = ifc_formant._ifc_analyze(y, fs, speaker, True)
    _, r64 = ifc_formant._ifc_analyze(y.astype(np.float64), fs, speaker, True)
    assert np.abs(r32 - r64).max() < 0.1   # Hz


def test_ifc_warmup_numba_runs_and_compiles_the_float32_signature():
    from phonlab.acoustic import ifc_formant
    ifc_formant.ifc_warmup_numba(verbose=False)
    assert any("float32" in str(sig[0]) for sig in ifc_formant._ifc_frames.signatures)


def test_get_f0_acd_two_harmonics():
    """Two spectral peaks are enough for an f0 value: a high voice may have no more that pass the height test."""
    fs = 16000
    t = np.arange(fs) / fs
    x = np.sin(2 * np.pi * 250 * t) + 0.8 * np.sin(2 * np.pi * 500 * t)
    f0 = phon.get_f0_acd(x, fs).f0
    assert f0.notna().mean() > 0.95
    assert np.allclose(f0.dropna(), 250, atol=5)


@pytest.mark.parametrize("true_f0", [100, 160, 250])
def test_get_f0_srh_finds_the_fundamental(true_f0):
    """not twice the f0: the harmonics are looked up in the right bins of the spectrum"""
    fs = 16000
    t = np.arange(fs) / fs
    x = sum(np.sin(2 * np.pi * true_f0 * k * t) / k for k in range(1, 8))
    f0 = phon.get_f0_srh(x, fs, isResidual=True).f0
    assert abs(np.median(f0) - true_f0) < 3
