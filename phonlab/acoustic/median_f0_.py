import numpy as np

from ..utils.align_series import align_timeseries
from .shs import get_f0_shs
from .speech_sample_ import speech_sample
from .vad import VAD

SPEECH_DUR = 10    # seconds of speech, from the middle of the audio, that the median is measured in

def get_medianF0(x=None, fs=None, df=None, f0_range=[63, 400], threshold=0.9, scale=True,
                 min_frames=1, default=np.nan):
    '''The median fundamental frequency of the voiced frames of a recording.  ``phon.get_f0_shs()`` is used to measure f0 in x if df=None.

When f0 is measured here, it is measured in a sample of speech from near the middle of **x**: the parts of
the middle 40 seconds where the `probv` of ``phon.VAD()`` is above **threshold**, joined end to end.  If
that is less than 10 seconds of speech, a longer stretch around the middle is used.  Audio of 10 seconds or
less is used whole.

Parameters
==========

x : ndarray, default = None
    A one-dimensional array of audio samples.  Needed if **df** is not given.

fs : int, default = None
    The sampling rate of the audio in **x**.

df : DataFrame, default = None
    A dataframe with an `f0` (or `F0`) column of f0 measurements in Hz.  By default f0 is
    measured from **x** with `phon.get_f0_shs()`.

f0_range : list of two numbers, default = [63, 400]
    The lowest and highest f0 to consider, passed to `phon.get_f0_shs()` and `phon.VAD()`.

threshold : float (0-1), default = 0.9
    Passed to `phon.VAD()`: frames with a **probv** greater than this are voiced.

scale : bool, float or None, default = True
    Passed to `phon.get_f0_shs()` and `phon.VAD()`.

min_frames : int, default = 1
    The number of voiced frames with an f0 value that are needed to take a median.

default : float, default = NaN
    The value returned when there are fewer than **min_frames** of them.

Returns
=======

f0 : float
    The median f0 in Hz, or **default** if fewer than **min_frames** voiced frames have an f0 value.

Note
====

Only voiced frames are used, because f0 trackers also report values in
voiceless frames, which can move the median a long way.  Which frames
are voiced is taken from the `voiced` column of **df** if it has one.
Otherwise `phon.VAD()` is run on **x** (and merged with **df** on the
`sec` column).  If **df** is given without **x** and has no `voiced`
column, all of its rows are used.

Example
=======

.. code-block:: Python

    x, fs = phon.loadsig(example_file, chansel=[0])
    f0med = phon.get_medianF0(x, fs)  # using phon.get_f0_shs()

    f0df = phon.get_f0_acd(x, fs)  # using one of the other pitch trackers
    f0med = phon.get_medianF0(x, fs, df=f0df)  # calls phon.VAD() to select only voiced frames

    '''
    if df is None:
        if x is None or fs is None:
            raise ValueError('get_medianF0(): give the audio (`x` and `fs`) or a dataframe `df`.')
        x = speech_sample(x, fs, SPEECH_DUR, threshold=threshold, f0_range=f0_range, scale=scale)
        df = get_f0_shs(x, fs, f0_range=list(f0_range), scale=scale)

    column = next((c for c in ['f0', 'F0'] if c in df.columns), None)
    if column is None:
        raise KeyError('get_medianF0(): `df` has no `f0` or `F0` column.')
    f0 = df[column].to_numpy(dtype=float)

    if 'voiced' in df.columns:
        voiced = df['voiced'].to_numpy(dtype=bool)
    elif x is not None and fs is not None:
        vaddf = VAD(x, fs, f0_range=list(f0_range), threshold=threshold, scale=scale)
        voiced = align_timeseries(df[['sec']], vaddf, other_columns=['voiced'])['voiced'].to_numpy(dtype=bool)
    else:
        voiced = np.ones(len(f0), dtype=bool)

    f0 = f0[voiced & (f0 > 0)]     # (NaN is not > 0)
    return float(np.median(f0)) if len(f0) >= max(min_frames, 1) else default
