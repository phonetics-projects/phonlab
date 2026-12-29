
import threading
import warnings

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import skew

# peak amplitude (as a fraction of full scale, 1.0) that scale=True normalizes to: -1 dBFS
DEFAULT_PEAK = 0.89125

# peak='voiced': the search for the loudest peak that is in voiced speech (see _voiced_peak())
VOICED_BLOCK = 0.2        # seconds -- candidates are the peaks of the loudest blocks of this length
VOICED_WINDOW = 0.3       # seconds of audio around a candidate peak that are analyzed with VAD()
VOICED_STEP = 0.005       # seconds between VAD() frames
VOICED_THRESHOLD = 0.8    # VAD() probability of voicing that counts as voiced
VOICED_MIN_FRAMES = 8     # consecutive voiced frames (40 ms) needed within 50 ms of the peak
VOICED_MAX_TRIES = 40     # candidates examined before giving up
_search = threading.local()   # .active is True (in this thread) while _voiced_peak() is running VAD()


# the audio is inverted only when the skewness of its first difference is clearly negative: values near zero,
# which some recordings have, say nothing about the polarity
POLARITY_SKEW = -0.1


def _is_inverted(x):
    """True if the polarity of the audio in `x` appears to be inverted.

    At glottal closure air pressure changes quickly, so in speech with the usual polarity (positive pressure is a
    positive sample value) the first difference of the signal has larger excursions upward than downward: its
    skewness is positive.
    """
    d = np.diff(np.asarray(x, dtype=np.float64))
    if d.size < 3 or np.ptp(d) == 0:
        return False
    return bool(skew(d) < POLARITY_SKEW)


def _voiced_peak(x, fs):
    """Find the largest absolute amplitude of `x` that occurs during voicing.

    The loudest blocks of `x` (`VOICED_BLOCK` seconds long) are examined in order of their peak amplitude.
    The audio around the peak of a block (`VOICED_WINDOW` seconds) is analyzed with `VAD()`.  The peak
    is accepted if at least `VOICED_MIN_FRAMES` consecutive frames within 50 ms of it have a probability of
    voicing above `VOICED_THRESHOLD`.  Sustained voicing is required, because a click or a short burst
    in an otherwise quiet window can make a single frame look voiced.

    Returns (peak, found, tries): the peak amplitude (`None` if no candidate was accepted), whether one was
    accepted, and the number of candidates examined.
    """
    from ..acoustic.vad import VAD    # imported here because VAD() calls prep_audio()

    a = np.abs(np.asarray(x, dtype=np.float64))
    half = int(round(VOICED_WINDOW * fs / 2))
    if len(a) < 2 * half:
        return None, False, 0
    nb = max(1, int(round(VOICED_BLOCK * fs)))
    nblocks = -(-len(a) // nb)
    padded = np.pad(a, (0, nblocks * nb - len(a)))
    blocks = padded.reshape(nblocks, nb)
    bmax = blocks.max(axis=1)
    order = np.argsort(bmax)[::-1]

    tries = 0
    for b in order[:VOICED_MAX_TRIES]:
        if bmax[b] <= 0:
            break
        tries += 1
        i = int(b * nb + np.argmax(blocks[b]))
        i = min(i, len(a) - 1)
        start = min(max(i - half, 0), len(a) - 2 * half)   # a window of constant length, inside x
        window = np.asarray(x[start:start + 2 * half], dtype=np.float64)
        # VAD() calls prep_audio(), which must not start another search for a voiced peak (without end)
        # and must not change the random numbers that the caller gets (prep_audio() adds tiny noise)
        rng_state = np.random.get_state()
        _search.active = True
        try:
            frames = VAD(window, fs, step=VOICED_STEP)
        finally:
            _search.active = False
            np.random.set_state(rng_state)
        t_peak = (i - start) / fs
        near = frames.probv.to_numpy()[((frames.sec - t_peak).abs() <= 0.05).to_numpy()]
        run = best = 0
        for voiced in near > VOICED_THRESHOLD:
            run = run + 1 if voiced else 0
            best = max(best, run)
        if best >= VOICED_MIN_FRAMES:
            return float(a[i]), True, tries
    return None, False, tries



def prep_audio(x, fs, target_fs=32000, preemph = 0, scale = True, 
               add_tiny_noise = True, outtype = "float", pad_to = 0.0,
               fix_polarity = False, verbose = False, peak = 'voiced'):
    """Prepare an array of audio waveform samples for acoustic analysis. 
    
Parameters
==========
    x : array
        a one-dimensional numpy array with audio samples in it. 

    fs : int
          The sampling rate of the sound in **x**.
   
    target_fs : int, default=32000
        The desired sampling rate of the audio samples that will be returned by the function.  
        Set **target_fs = None** if you don't want to change the sampling rate.

    preemph : float, default = 0
        how much high frequency preemphasis to apply (between 0 and 1).

    scale: boolean or float, default = True
        normalize the signal based on its absolute peak amplitude.

        - **True** is the same as -1 dBFS, scales the peak to 0.89125 of full scale
        - **False** (or None) leaves the amplitude as it is.
        - A **number** scales the peak to that many dB relative to full scale (dBFS), like sox's `gain -n`.  For example, **scale = 0** puts the peak at full scale (amplitude 1.0) and **scale = -3** puts it at about 0.71. Full scale is an amplitude of 1.0 for float samples, and 32767 for 16 bit integers.
        - Values above 0 produce samples outside of **[-1, 1]**, which will be clipped (with a warning) if **outtype** is "int".

    add_tiny_noise: boolean, default = True
        replace any exact-zero samples (e.g. digital silence, or the samples added by `pad_to`) with a tiny
        bit of random noise, to avoid problematic waveforms with runs of zero amplitude. Samples that are
        already nonzero are left untouched, so real recordings are unaffected -- this only matters for
        synthetic or padded silence.

    pad_to: float, default = 0.0
        add samples so duration is a multiple of `pad_to`. For example, if the duration is 1.99 seconds 
        and `pad_to` is 0.1 then the signal will be padded to 2.0 seconds

    fix_polarity: boolean, default = False
        Apply a heuristic to ensure that positive pressure in an acoustic waveform is represented as a positive value.
        The waveform is inverted if the skewness of its first difference is below -0.1, because in speech the
        fastest changes (at glottal closure) are upward.  When the evidence is weak the audio is left as it is.  It was tested on speech, and is not reliable for
        other kinds of sound.

    outtype : string {"float", "int"}, default = "float"
        The "int" waveform is 16 bit integers - in the range from [-32768, 32767].
        The "float" waveform is 32 bit floating point numbers - in the range from [-1, 1].
        When converting to integers, samples outside of [-1, 1] are clipped and a warning is issued.

    verbose : boolean, default = False
        Print information about the processing.

    peak : string {"absolute", "voiced"}, default = "voiced"
        Where to find the maximum loudness in the audio when scaling the amplutude.

        - **"absolute"** is the largest absolute sample value in the audio.  A click, a pop or a burst of noise that is louder than the speech then sets the level of everything else.
        - **"voiced"** is the largest absolute sample value that occurs in voiced speech.  A peak is considered to be in voiced speech when `VAD()` finds voicing sustained for at least 40 ms around it.  Peaks that are not in voicing (clicks, taps, short bursts of noise) do not set the level, so they can end up above the target level (and above full scale, which `outtype = "int"` clips). Sustained tones, and other periodic sounds that `VAD()` scores as voiced, are not rejected and can set the level.

        If no voiced peak is found (no voicing, or less than 0.3 seconds of audio) the absolute peak is used.  A warning says so when `verbose` is True.
    

Returns
=======
    y : ndarray
        a 1D numpy array with audio samples 
    
    fs : int
        the sampling rate of the audio in **y**.

Note
====
By default, this function will return audio with a sampling rate of 32 kHz and scaled so that the peak amplitude is -1 dBFS (0.89125).

Example
=======
Open a sound file and prepare it for acoustic analysis.  By default, prep_audio() will 
resample the audio to a sampling rate of 32000, and scale the peak amplitude to -1 dBFS.
In this example, we have also asked the function to apply a preemphasis factor of 1 (about 6dB/octave).

.. code-block:: Python

    y,fs = phon.loadsig("sound.wav",chansel=[0])
    x,fs = phon.prep_audio(y, fs, preemph=1)

Take the right channel, and resample to 16,000 Hz

.. code-block:: Python

    *chans,fs = phon.loadsig("sound.wav")
    print(f'the old sampling rate is: {fs}')
    y,fs = phon.prep_audio(chans[1],fs, target_fs=16000)
    print(f'the new sampling rate is: {fs}')

    """
    
    if peak not in ('absolute', 'voiced'):
        raise ValueError(f"prep_audio(): peak must be 'absolute' or 'voiced', not {peak!r}")

    if target_fs == None:
        target_fs = fs
        
    if target_fs==fs:
        x2 = np.array(x, copy=True)  # always copy, so callers never get back a view of their input buffer
    else:
        if verbose: 
            print(f'Prep Audio: Resampling from {fs} to {target_fs}')
        cd = np.gcd(fs,target_fs)   # common denominator   
        x2 = resample_poly(x,up=target_fs/cd, down=fs/cd)
            
    if fix_polarity:
        if verbose:
            print("Prep Audio: setting the polarity of the signal")
        if _is_inverted(x2):  x2 = -x2   #  set the polarity of the signal
        
    if scale is not None:
        if isinstance(scale, (bool, np.bool_)):   # scale=True or scale=False
            target_peak = DEFAULT_PEAK if scale else None
        else:                                     # scale is a number of dBFS
            target_peak = 10 ** (float(scale) / 20)
        if target_peak is not None:
            if verbose:
                print(f"Prep Audio: Scale amplitude to be {target_peak*100:.1f} of full scale")
            ref_peak = np.max(np.abs(x2))
            if peak == 'voiced' and ref_peak > 0 and not getattr(_search, 'active', False):
                voiced_peak, found, tries = _voiced_peak(x2, target_fs)
                if found:
                    if verbose:
                        print(f"Prep Audio: the voiced peak ({voiced_peak:.4g}) was found after trying {tries} peak(s); "
                              f"the overall peak is {ref_peak:.4g}")
                    ref_peak = voiced_peak
                elif verbose:
                    warnings.warn("Prep Audio: no peak in voiced speech was found, so the audio is scaled by its "
                                  "overall peak (peak='voiced' needs at least 0.3 seconds of audio with voicing in it).",
                                  UserWarning, stacklevel=2)
            if ref_peak > 0:
                x2 = x2 / ref_peak * target_peak
            # else: x2 is all zeros (a fully silent signal) -- dividing by peak here would be a
            # divide by zero, producing nan/inf that then propagates through everything downstream.
            # Leave x2 as is.

    if pad_to > 0:
        # Pad to an exact multiple of the frame length in *samples*, not just in time -- when
        # pad_to*target_fs isn't a whole number (e.g. 0.05 sec at 22050 Hz = 1102.5 samples),
        # padding to a time boundary can still leave a sample-count remainder for anything that
        # reshapes the output into frames of round(pad_to*target_fs) samples.
        frame_len = max(1, round(pad_to * target_fs))
        remainder = len(x2) % frame_len
        extra_samples = 0 if remainder == 0 else frame_len - remainder
        if extra_samples > 0:
            x2 = np.concatenate((x2, np.zeros(extra_samples, dtype=x2.dtype)))
        if verbose:
            print(f"Prep Audio: Padding signal to a multiple of {pad_to} sec ({frame_len} samples), which involves adding {extra_samples} extra samples.")

    if (preemph > 0):
        if verbose:
            print(f"Prep Audio: apply preemphasis factor {preemph}")
        y = np.append(x2[0], x2[1:] - preemph * x2[:-1])  # apply pre-emphasis
    else:
        y = x2

    if add_tiny_noise:
        # only exact-zero samples get jittered (digital silence, or the padding above) -- real
        # recordings essentially never contain literal zeros, so this leaves them bit-identical
        # across repeated calls instead of dithering every sample.
        if verbose:
            print("Prep Audio: adding tiny noise in place of samples that are exactly zero")
        zero_mask = (y == 0)
        n_zero = int(np.count_nonzero(zero_mask))
        if n_zero > 0:
            y[zero_mask] = (((np.random.rand(n_zero) - 0.5) * 0.00001).astype(y.dtype))
    
    if outtype == "int" or outtype == "int16":
        if verbose:
            print("Prep Audio: convert audio to 16 bit integers")
        peak_out = np.max(np.abs(y)) if len(y) > 0 else 0.0
        if peak_out > 1.0:
            n_clipped = int(np.count_nonzero(np.abs(y) > 1.0))
            warnings.warn(
                f"Prep Audio: {n_clipped} samples ({100 * n_clipped / len(y):.3g}%) exceed full scale "
                f"(peak = {20 * np.log10(peak_out):.2f} dBFS) and will be clipped when converting to "
                f"integers. Use a lower scale value or reduce the pre-emphasis to avoid clipping.",
                UserWarning, stacklevel=2)
            y = np.clip(y, -1.0, 1.0)
        y = np.rint(np.iinfo(np.int16).max * y).astype(np.int16)

    return y,target_fs
