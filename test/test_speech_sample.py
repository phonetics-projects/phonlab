"""speech_sample(): the speech from the middle of a signal that choose_order() and choose_speaker() measure."""
from pathlib import Path

import numpy as np
import phonlab as phon
from phonlab.acoustic.speech_sample_ import speech_sample

HERE = Path(__file__).parent


def recording():
    return phon.loadsig(HERE / "s1202a.wav", chansel=[0])


def test_short_audio_is_unchanged():
    x, fs = recording()
    assert speech_sample(x[:5 * fs], fs) is not None
    np.testing.assert_array_equal(speech_sample(x[:5 * fs], fs), x[:5 * fs])


def test_long_audio_gives_speech_from_the_middle():
    x, fs = recording()
    y = speech_sample(x, fs)
    assert 5 * fs <= len(y) <= 20 * fs
    # only the middle of the signal matters
    changed = x.copy()
    changed[:60 * fs] = 0
    changed[-60 * fs:] = 0
    np.testing.assert_array_equal(speech_sample(changed, fs), y)


def test_more_audio_is_taken_when_the_middle_has_little_speech():
    x, fs = recording()
    x = x[108 * fs:168 * fs]   # a minute with plenty of speech
    quiet = np.concatenate([x, np.zeros(120 * fs, dtype=x.dtype), x])
    assert len(speech_sample(quiet, fs)) >= 5 * fs


def test_audio_without_speech_is_used_as_it_is():
    fs = 16000
    x = 0.1 * np.random.default_rng(0).standard_normal(30 * fs)
    np.testing.assert_array_equal(speech_sample(x, fs), x[5 * fs:25 * fs])


def test_choosers_accept_a_long_recording():
    x, fs = recording()
    assert phon.choose_order(*phon.prep_audio(x, fs, target_fs=12000)) % 2 == 0
    speaker, deltaF = phon.choose_speaker(x, fs)
    assert speaker == 1 and 1100 < deltaF < 1250
