"""choose_order() pools the BIC of several frames, at different peaks of the amplitude envelope."""
import sys

import numpy as np
import pytest
from scipy.signal import lfilter

import phonlab as phon

FS = 16000


def vowel(dur=0.25, f0=120, formants=((700, 80), (1200, 90), (2600, 120)), fs=FS):
    """A pulse train through a cascade of resonators."""
    x = np.zeros(int(dur * fs))
    x[::int(fs / f0)] = 1.0
    for f, bw in formants:
        r = np.exp(-np.pi * bw / fs)
        x = lfilter([1.0], [1.0, -2 * r * np.cos(2 * np.pi * f / fs), r * r], x)
    return x / np.max(np.abs(x))


def utterance(n_vowels, gap=0.15, fs=FS):
    pause = np.zeros(int(gap * fs))
    parts = [pause]
    for k in range(n_vowels):
        parts += [vowel(formants=((500 + 60 * k, 80), (1100 + 90 * k, 90), (2600, 120))), pause]
    rng = np.random.default_rng(1)
    x = np.concatenate(parts)
    return x + 1e-4 * rng.standard_normal(len(x))


def n_frames_used(x, capsys, **kw):
    phon.choose_order(x, FS, verbose=True, **kw)
    out = capsys.readouterr().out
    return int(out.split("from ")[1].split(" frames")[0])


def test_returns_an_even_order_in_range():
    x = utterance(6)
    order = phon.choose_order(x, FS)
    assert isinstance(order, int)
    assert order % 2 == 0 and 14 <= order <= 22


def test_uses_ten_frames_at_different_vowels(capsys):
    assert n_frames_used(utterance(12), capsys) == 10
    assert n_frames_used(utterance(12), capsys, n_frames=4) == 4
    assert n_frames_used(utterance(12), capsys, n_frames=1) == 1


def test_a_single_vowel_still_gives_ten_frames(capsys):
    x = vowel(dur=0.4)
    assert n_frames_used(x, capsys) == 10
    order = phon.choose_order(x, FS)
    assert order % 2 == 0


def test_a_very_short_signal_uses_the_frames_that_fit(capsys):
    x = vowel(dur=0.05)
    n = n_frames_used(x, capsys)
    assert 1 <= n < 10
    assert phon.choose_order(x, FS) % 2 == 0


def test_the_level_of_the_audio_does_not_matter():
    x = utterance(8)
    assert phon.choose_order(x, FS) == phon.choose_order(0.003 * x, FS)
    assert phon.choose_order(x, FS, robust=True) == phon.choose_order(0.003 * x, FS, robust=True)


def test_robust_runs_on_silence_and_on_speech():
    assert phon.choose_order(np.zeros(FS), FS, robust=True) % 2 == 0
    assert phon.choose_order(utterance(5), FS, robust=True) % 2 == 0


def test_the_base_argument_was_removed():
    with pytest.raises(TypeError):
        phon.choose_order(vowel(), FS, base="coef")
    with pytest.raises(TypeError):
        phon.RLPC_formants(vowel(), FS, base="BIC")


def test_faint_noise_around_a_vowel_is_not_used(monkeypatch):
    module = sys.modules["phonlab.acoustic.choose_order_"]
    frames = []
    real_lpc = module.lpc
    monkeypatch.setattr(module, "lpc", lambda y, order: frames.append(y) or real_lpc(y, order=order))
    rng = np.random.default_rng(0)
    x = 0.003 * rng.standard_normal(4 * FS)
    x[2 * FS:2 * FS + FS // 4] += vowel(dur=0.25)
    phon.choose_order(x, FS)
    assert frames and all(np.abs(f).max() > 0.05 for f in frames)


def test_returns_one_step_above_the_lowest_bic(capsys):
    order = phon.choose_order(utterance(6), FS, verbose=True)
    best = int(capsys.readouterr().out.split("lowest BIC at order ")[1].split(",")[0])
    assert order == min(best + 2, 22)


def test_long_audio_is_searched_in_stretches(monkeypatch):
    module = sys.modules["phonlab.acoustic.choose_order_"]
    lengths = []
    real = module.amplitude_envelope

    def spy(y, fs, **kw):
        lengths.append(len(y) / fs)
        return real(y, fs, **kw)

    monkeypatch.setattr(module, "amplitude_envelope", spy)
    x = np.tile(utterance(10), 30)  # about 2 minutes
    order = phon.choose_order(x, FS)
    assert lengths == [10] * 6
    assert order % 2 == 0
    lengths.clear()
    phon.choose_order(x[:30 * FS], FS)
    assert lengths == [30]
