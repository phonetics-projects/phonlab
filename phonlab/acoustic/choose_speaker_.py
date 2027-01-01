import warnings

import numpy as np

from ..acoustic.rlpc import RLPC_formants
from ..acoustic.speech_sample_ import speech_sample
from ..acoustic.vowel_norm import get_deltaF
from ..utils.voicing import add_voicing_info

# deltaF (Hz) from RLPC_formants() that separates the long vocal tract preset of IFC_formants()
# (speaker 0, below) from the medium one (speaker 1, at or above)
DELTAF_CUT = 1090
MIN_DURATION = 0.05   # seconds; shorter stretches are too short to analyze

def choose_speaker(x, fs, start=0, end=-1, verbose=False):
    '''
    Choose the `speaker` preset of `phon.IFC_formants()` from the talker's vocal tract length.

    Formants are measured with `phon.RLPC_formants()` in a sample of speech from near the middle of
    the audio: the parts of the middle 20 seconds where the `probv` of `phon.VAD()` is above 0.9, joined
    end to end (a longer stretch is used if that is less than 5 seconds of speech).  deltaF
    (`phon.get_deltaF()`) is computed over the voiced frames, and the talker is assigned to the
    long vocal tract preset (0) if deltaF is below 1090 Hz, and to the medium preset (1) otherwise.

Parameters
==========

x : ndarray
    A one-dimensional array of audio samples.

fs : int
    The sampling rate of the audio in **x**.

start : float, default = 0
    Start time, in seconds, of the stretch of audio to take the sample from.

end : float, default = -1
    End time, in seconds, of the stretch of audio to take the sample from.  -1 means the end of **x**, and a
    time past the end of **x** is treated the same way.

verbose : bool, default = False
    Print the deltaF that was measured and the preset that was chosen.

Returns
=======

speaker : int
    0 (long vocal tract) or 1 (medium vocal tract).

deltaF : float
    The deltaF (Hz) that was measured, which can be passed to `DPPT_formants()`.  It is NaN
    when nothing could be measured.

Raises
======

ValueError
    if **start** and **end** do not select any audio.

Warns
=====

UserWarning
    if no voiced frames were found, or the stretch is shorter than 0.05 s, in which case speaker 0
    and a deltaF of NaN are returned.

Note
====

The stretch should be speech from **one talker**, with a variety of vowels.  The function aims for
5 seconds of speech.  A single vowel is not enough, because deltaF then depends on which vowel it is.

The preset for short vocal tracts (2) is never chosen.  The 1090 Hz boundary was set with adult
talkers (the VTR database) and has not been tested with children; pass `speaker=2` to
`IFC_formants()` yourself if it is appropriate.

Example
=======

`IFC_formants(x, fs, speaker=-1)` calls this function on the audio it is given.  Call it directly
when the middle of the recording is not representative of the talker.

.. code-block:: Python

    x, fs = phon.loadsig(example_file, chansel=[0])
    speaker, deltaF = phon.choose_speaker(x, fs, start=30, end=45)
    fmtsdf = phon.IFC_formants(x, fs, speaker=speaker)
    '''
    first = max(int(round(start * fs)), 0)
    last = len(x) if end == -1 else min(int(round(end * fs)), len(x))
    if last <= first and len(x) > 0:
        raise ValueError(f'choose_speaker(): start={start!r}, end={end!r} selects no audio '
                         f'(the audio is {len(x)/fs:.3f} s long)')
    stretch = x[first:last]
    if len(stretch) < MIN_DURATION * fs:
        warnings.warn('choose_speaker(): the audio is too short to measure, using speaker=0', stacklevel=2)
        return 0, np.nan

    stretch = speech_sample(stretch, fs)
    df, _ = RLPC_formants(stretch, fs)
    df = add_voicing_info(stretch, fs, df, voiced_only=['F1', 'F2', 'F3', 'F4'])
    if not df['F1'].notna().any():
        warnings.warn('choose_speaker(): no voiced frames were found, using speaker=0', stacklevel=2)
        return 0, np.nan

    deltaF = get_deltaF(df)
    speaker = 0 if deltaF < DELTAF_CUT else 1
    if verbose:
        print(f'choose_speaker(): deltaF = {deltaF:.0f} Hz, speaker = {speaker}')
    return speaker, float(deltaF)
