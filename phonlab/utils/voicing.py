import warnings

import numpy as np

from ..acoustic.vad import VAD
from .align_series import align_timeseries

# VAD() columns that depend on the threshold, so they always replace columns of the same name
_VOICING_COLUMNS = ['probv', 'voiced']

def add_voicing_info(x, fs, df, threshold=0.5, voiced_only=None, scale=True):
    '''
    Add the voicing measurements of `phon.VAD()` to a time series dataframe, and remove
    measurements that were taken in voiceless frames.  

Parameters
==========

x : ndarray
    A one-dimensional array of audio samples, the audio that **df** was made from.

fs : int
    The sampling rate of the audio in **x**.

df : DataFrame
    Time series data with a `sec` column, as produced by one of the phonlab analysis
    functions such as `LPC_formants()` or `get_f0()`.

threshold : float (0-1), default = 0.5
    Passed to `phon.VAD()`: frames with a **probv** greater than this are voiced.

voiced_only : list of str, default = None
    Names of columns of **df** whose values are replaced by NaN in voiceless frames.
    Use None (or an empty list) to add the voicing columns without removing anything.

scale : bool, float or None, default = True
    Passed to `prep_audio()`.  The VAD() algorithm was trained on audio that was
    peak-normalized to -1 dBFS (the default value when `scale=True`).  When a long recording
    is analyzed in chunks, scale the whole recording once with `prep_audio(scale=True)` and
    then pass `scale=None` to this function, so that every chunk is analyzed at the same level.

Returns
=======

df : DataFrame
    A copy of the input dataframe with the columns of `phon.VAD()` added, aligned in time
    with `phon.align_timeseries()`, and with the `voiced_only` filtering applied.  Where
    **df** already has a column with the same name as one from `VAD()` (for example `f0`),
    the column of **df** is kept, except that `probv` and `voiced` are always replaced.

Raises
======

KeyError
    if **df** has no `sec` column, or lacks a column named in **voiced_only**.

ValueError
    if **df** has times outside the duration of **x**, so it was not made from this audio.
    There is also a warning if the times of **df** start or end more than 0.5 seconds
    from the start or end of **x**.

Example
=======

.. code-block:: Python

    x, fs = phon.loadsig(example_file, chansel=[0])
    fmtsdf = phon.LPC_formants(x, fs)
    fmtsdf = phon.add_voicing_info(x, fs, fmtsdf, voiced_only=['F1','F2','F3','F4'])

    f0df = phon.get_f0(x, fs)
    f0df = phon.add_voicing_info(x, fs, f0df, voiced_only=['f0'])
    '''
    if voiced_only is None:
        voiced_only = []
    elif isinstance(voiced_only, str):
        voiced_only = [voiced_only]
    else:
        voiced_only = list(voiced_only)

    missing = [c for c in ['sec'] + voiced_only if c not in df.columns]
    if missing:
        raise KeyError(f'add_voicing_info(): column(s) {missing} not found in `df`.  '
                       'Name the columns to filter in `voiced_only`, or use voiced_only=None.')

    duration = len(x) / fs
    first, last = df['sec'].min(), df['sec'].max()
    if first < -0.05 or last > duration + 0.05:
        raise ValueError(f'add_voicing_info(): `df` has times from {first:.3f} to {last:.3f} s, but '
                         f'the audio is {duration:.3f} s long.  Is `df` from this audio?')
    if first > 0.5 or duration - last > 0.5:
        warnings.warn(f'add_voicing_info(): `df` covers {first:.3f} to {last:.3f} s of audio that is '
                      f'{duration:.3f} s long.  Check that `df` is from this audio and that `fs` is '
                      'its sampling rate.', stacklevel=2)

    vaddf = VAD(x, fs, threshold=threshold, scale=scale)
    out = align_timeseries(df.drop(columns=_VOICING_COLUMNS, errors='ignore'), vaddf, ts='sec')

    for c in voiced_only:
        out[c] = out[c].where(out['voiced'].astype(bool), np.nan)

    return out
