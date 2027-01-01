import functools
import inspect
import warnings

import numpy as np

from ..utils.align_series import align_timeseries
from .speech_sample_ import speech_mask, speech_sample

HIGH_FACTOR = 1.75    # f0_range = [default[0], HIGH_FACTOR * q75]
SPEECH_DUR = 20       # seconds of speech, from the middle of the audio, that f0 is measured in
THRESHOLD = 0.9       # frames are speech where the `probv` of VAD() is above this
STEP = 0.005


def get_f0_range(x, fs, start=0, end=-1, min_voiced=2.0, default=[60, 400], verbose=False, min_speech=10.0):
    '''
    Choose the `f0_range` of the pitch tracking functions to suit the talker.

    Only the top of the range is fitted to the talker.  f0 is measured with `phon.get_f0_shs()` (searching the **default** range) in the frames where
    the `probv` of `phon.VAD()` is above 0.9, and the range is [default[0], 1.75 * q75], where q75 is the 75th
    percentile of those values.  The lower limit stays low, so that low tones and creaky voice are not cut off.

    A range is only fitted to **min_speech** (10 seconds) or more of speech, counted as the time where `probv` is
    above 0.9, with 25 ms on each side.  With less, **default** is returned and you are warned: join more of
    the talker's speech, choose the range from that, and pass it to the calls on the shorter pieces.

    Audio longer than 20 seconds is first reduced to a sample of speech from near its middle: the parts of the
    middle 80 seconds where `probv` is above 0.9, joined end to end (a longer stretch is used if that is less
    than 20 seconds of speech).

Parameters
==========

x : ndarray
    A one-dimensional array of audio samples from **one talker**.

fs : int
    The sampling rate of the audio in **x**.

start : float, default = 0
    Start time, in seconds, of the stretch of audio to measure.

end : float, default = -1
    End time, in seconds, of the stretch of audio to measure.  -1 means the end of **x**.

min_voiced : float, default = 2.0
    The amount of voiced speech, in seconds, also needed to choose a range.  With less, **default** is returned.

default : list of two numbers, default = [60, 400]
    The range returned when there is less than **min_speech** of speech or **min_voiced** of voiced speech.  Its lower limit is also the
    lower limit of a fitted range.

verbose : bool, default = False
    Print the amount of voiced speech and the range that was chosen.

min_speech : float, default = 10.0
    The amount of speech, in seconds, needed to choose a range.  With less, **default** is returned.

Returns
=======

f0_range : list of two integers
    The lowest and highest f0 (Hz), to pass as `f0_range` to the pitch tracking functions.

Warns
=====

UserWarning
    if there is not enough speech, so **default** is returned.

Note
====

The 75th percentile of a short recording depends on what happened to be said.  In a recording of an
interview, q75 of a stretch with 5 s of speech was within 10% of q75 of the whole recording in only about a
quarter of the samples, and with 10 to 60 s in about half: the talker's pitch changed from one part of the
conversation to another.

When you work with a long file, or many files from the same talker, choose the range once, from a stretch
or a concatenation with plenty of speech, and pass it to the later calls.

Example
=======

.. code-block:: Python

    x, fs = phon.loadsig(long_file, chansel=[0])
    f0_range = phon.get_f0_range(x, fs)   # once for this talker

    for chunk in chunks:
        df = phon.get_f0_acd(chunk, fs, f0_range=f0_range)
    '''
    from .shs import get_f0_shs      # imported here: those modules use this one
    from .vad import VAD

    first = max(int(round(start * fs)), 0)
    last = len(x) if end == -1 else min(int(round(end * fs)), len(x))
    stretch = x[first:last]

    if len(stretch) > SPEECH_DUR * fs:
        stretch = speech_sample(stretch, fs, SPEECH_DUR, threshold=THRESHOLD)

    f0 = np.empty(0)
    speech = 0.0                                  # seconds
    if len(stretch) >= min_speech * fs and len(stretch) > 0.1 * fs:   # else there cannot be enough speech
        vad = VAD(stretch, fs, step=STEP, threshold=THRESHOLD)
        speech = speech_mask(vad, len(stretch), fs, THRESHOLD)[1].sum() / fs
    else:
        speech = len(stretch) / fs                # the most speech that it could hold
    if speech >= min_speech and len(stretch) > 0.1 * fs:
        df = get_f0_shs(stretch, fs, f0_range=list(default), step=STEP)
        voiced = align_timeseries(df[['sec']], vad, other_columns=['voiced'])['voiced'].to_numpy(dtype=bool)
        f0 = df['f0'].to_numpy(dtype=float)[voiced]
        f0 = f0[f0 > 0]

    seconds = len(f0) * STEP
    if speech < min_speech or seconds < min_voiced or len(f0) == 0:
        found = (f'at most {speech:.1f} s of speech ({min_speech} s needed)' if speech < min_speech else
                 f'{seconds:.1f} s of voiced speech ({min_voiced} s needed)')
        warnings.warn(f'get_f0_range(): found {found}, using f0_range={list(default)}.  Join more of the '
                      f'talker\'s speech, choose the range from that, and pass it to later calls.',
                      stacklevel=_stacklevel())
        return list(default)

    q75 = np.percentile(f0, 75)
    f0_range = [default[0], int(round(HIGH_FACTOR * q75))]
    if verbose:
        print(f'get_f0_range(): {seconds:.1f} s of voiced speech, q75 = {q75:.0f} Hz, f0_range = {f0_range}')
    return f0_range


def _stacklevel():
    """The `stacklevel` that makes a warning point at the first caller outside of phonlab."""
    frame, level = inspect.currentframe().f_back, 1
    while frame is not None and frame.f_globals.get('__name__', '').startswith('phonlab.'):
        frame, level = frame.f_back, level + 1
    return level


def auto_f0_range(func):
    """Decorator for pitch trackers, whose first two arguments are the audio and its sampling rate: when
    `f0_range` is None it is chosen with `get_f0_range()`.  The range used is put in `df.attrs['f0_range']`."""
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments['f0_range'] is None:
            x, fs = list(call.arguments.values())[:2]
            call.arguments['f0_range'] = get_f0_range(x, fs)
        f0_range = [float(v) if v != int(v) else int(v) for v in call.arguments['f0_range']]
        result = func(*call.args, **call.kwargs)
        if hasattr(result, 'attrs'):
            result.attrs['f0_range'] = f0_range
        return result

    return wrapper
