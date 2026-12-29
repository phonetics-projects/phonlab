import functools
import inspect
import warnings

import numpy as np

from ..utils.align_series import align_timeseries

HIGH_FACTOR = 1.5     # f0_range = [default[0], HIGH_FACTOR * q75] (the upper limit of Hirst, 2012)
SEARCH_STRETCHES = 6  # in long audio, f0 is measured in this many stretches ...
STRETCH_DUR = 10      # ... of this many seconds each, spread evenly through the signal
STEP = 0.005


def get_f0_range(x, fs, start=0, end=-1, min_voiced=2.0, default=[60, 400], verbose=False):
    '''
    Choose the `f0_range` of the pitch tracking functions to suit the talker.

    Only the top of the range is fitted to the talker.  f0 is measured with `phon.get_f0()` in the frames that
    `phon.VAD()` finds voiced, and the range is [default[0], 1.5 * q75], where q75 is the 75th percentile of
    those values.  The upper limit is that of Hirst (2012); the lower limit stays low, so that low tones and
    creaky voice are not cut off.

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
    The amount of voiced speech, in seconds, needed to choose a range.  With less, **default** is returned.

default : list of two numbers, default = [60, 400]
    The range returned when there is less than **min_voiced** of voiced speech.  Its lower limit is also the
    lower limit of a fitted range.

verbose : bool, default = False
    Print the amount of voiced speech and the range that was chosen.

Returns
=======

f0_range : list of two integers
    The lowest and highest f0 (Hz), to pass as `f0_range` to the pitch tracking functions.

Warns
=====

UserWarning
    if there is not enough voiced speech, so **default** is returned.

Note
====

Percentiles of a short recording depend on what happened to be said, so they are a poor guide to the talker's
range.  In the FDA evaluation database, upper limits taken from 0.5 s of voiced speech left up to 25% of a
talker's f0 values above the range, and limits from 2 s of speech up to 3%.  A single short sentence does not
have 2 s of voicing.

When you work with a long file, or many files from the same talker, choose the range once, from a stretch
or a concatenation with plenty of speech, and pass it to the later calls.

Audio longer than 60 seconds is measured in six 10 second stretches spread evenly from the start to the end.

References
==========
    D. Hirst (2012) The analysis by synthesis of speech melody: from data to models.
    `Journal of Speech Sciences`, 1(1), 55-83.

Example
=======

.. code-block:: Python

    x, fs = phon.loadsig(long_file, chansel=[0])
    f0_range = phon.get_f0_range(x, fs)   # once for this talker

    for chunk in chunks:
        df = phon.get_f0_acd(chunk, fs, f0_range=f0_range)
    '''
    from .get_f0_ import get_f0      # imported here: those modules use this one
    from .vad import VAD

    first = max(int(round(start * fs)), 0)
    last = len(x) if end == -1 else min(int(round(end * fs)), len(x))
    stretch = x[first:last]

    n = int(STRETCH_DUR * fs)
    if len(stretch) > SEARCH_STRETCHES * n:
        starts = np.linspace(0, len(stretch) - n, SEARCH_STRETCHES).astype(int)
        stretch = np.concatenate([stretch[s:s + n] for s in starts])

    f0 = np.empty(0)
    if len(stretch) >= min_voiced * fs and len(stretch) > 0.1 * fs:   # else there cannot be enough voicing
        df = get_f0(stretch, fs, step=STEP)
        vad = VAD(stretch, fs, step=STEP)
        voiced = align_timeseries(df[['sec']], vad, other_columns=['voiced'])['voiced'].to_numpy(dtype=bool)
        f0 = df['f0'].to_numpy(dtype=float)[voiced]
        f0 = f0[f0 > 0]

    seconds = len(f0) * STEP
    if seconds < min_voiced or len(f0) == 0:
        warnings.warn(f'get_f0_range(): {seconds:.1f} s of voiced speech found ({min_voiced} s needed), using '
                      f'f0_range={list(default)}.  Choose the range from a longer stretch of the talker\'s speech.',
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
