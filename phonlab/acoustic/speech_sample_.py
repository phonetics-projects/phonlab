import numpy as np
from scipy.ndimage import maximum_filter1d

SEARCH_FACTOR = 4    # look for speech in this many times the amount wanted, from the middle of the signal
THRESHOLD = 0.9      # frames of speech are those where the `probv` of VAD() is above this
PAD = 0.025          # seconds kept on each side of those frames
MIN_SPEECH = 1.0     # with less speech than this, use the audio as it is


def speech_mask(vad, n, fs, threshold=THRESHOLD):
    '''
    Which of `n` audio samples are speech, from the dataframe that `phon.VAD()` returned for them.

    Returns two boolean arrays: the samples where `probv` is above `threshold`, and those samples with PAD
    seconds added on each side.
    '''
    sec = np.arange(n) / fs
    speech = np.interp(sec, vad.sec, (vad.probv > threshold).astype(float)) > 0.5
    pad = int(PAD * fs)
    # a sample is kept if there is speech within `pad` samples of it; this is much faster than np.convolve()
    keep = maximum_filter1d(speech.view(np.uint8), 2*pad + 1, mode='constant').astype(bool)
    return speech, keep


def speech_sample(x, fs, speech_dur=5, threshold=THRESHOLD, f0_range=[63, 400], scale=True):
    '''
    A sample of speech from near the middle of `x`, for measuring things about the talker.

    Audio no longer than `speech_dur` seconds is returned unchanged.  Otherwise `phon.VAD()` is run on the
    middle 4*`speech_dur` seconds, and the stretches where `probv` is above `threshold` are joined end to end.
    If they add up to less than `speech_dur` seconds, twice as much audio is taken, and so on up to the whole
    signal.  If even the whole signal has less than MIN_SPEECH of speech (whispering, or sounds that are not
    speech), the middle 4*`speech_dur` seconds are returned unfiltered.

    `f0_range` and `scale` are passed to `phon.VAD()`.
    '''
    from .vad import VAD    # imported here: the modules that VAD() uses import this one's callers

    if len(x) <= speech_dur * fs:
        return x

    def middle(seconds):
        n = min(int(seconds * fs), len(x))
        start = (len(x) - n) // 2
        return x[start:start + n]

    seconds = SEARCH_FACTOR * speech_dur
    while True:
        stretch = middle(seconds)
        vad = VAD(stretch, fs, f0_range=list(f0_range), step=0.005, scale=scale)
        speech, keep = speech_mask(vad, len(stretch), fs, threshold)
        if keep.sum() >= speech_dur * fs or len(stretch) == len(x):
            break
        seconds *= 2

    if speech.sum() < MIN_SPEECH * fs:   # not counting the padding
        return middle(SEARCH_FACTOR * speech_dur)
    return stretch[keep]
