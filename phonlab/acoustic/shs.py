from ..utils.prep_audio_ import prep_audio
from .f0_range_ import auto_f0_range

import numpy as np
from librosa import util
from scipy.interpolate import interp1d
from numpy.fft import rfft, rfftfreq
from pandas import DataFrame
from ..utils.validate import positive_step, step_samples

def _maxarg(x,axis = -1):
    try:
        idx = np.argmax(x,axis=axis)
        val = np.max(x,axis=axis)
    except:
        idx = 0
        val = np.nan
        
    return idx,val

@positive_step
@auto_f0_range
def get_f0_shs(x,fs, f0_range=None, length=None, step=0.005, shr_threshold = 0.2, target_time=None, scale=True):
    ''' Pitch determination with Xuejing Sun's (2002) Subharmonic-to-Harmonic Ratio (SHR) method, a relative of
the subharmonic summation method of Hermes (1988).  In addition to f0, the function returns the SHR, which
measures how strong a subharmonic (at half of the vocal fold pulse rate) is, as happens when alternate
glottal pulses differ, for example in diplophonic or creaky voice.

The spectrum is put on a log2 frequency axis, where the multiples of a frequency are fixed distances apart.  For
each candidate frequency **c** (from half of the bottom of **f0_range** to half of its top) the amplitudes at the
even multiples of **c** (2c, 4c, ...) are added up, and the sum of the amplitudes at the odd multiples (c, 3c,
...) is subtracted.  The best candidate is found, and then a second one an octave above it.  If the second
candidate is strong enough (SHR at or below **shr_threshold**) it is chosen.  f0 is twice the chosen candidate.

Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        Sampling rate of **x**
    f0_range : an array of two numbers, default=None
        The expected range for f0.  With None it is chosen to suit the talker with `phon.get_f0_range()`, which
        needs 2 seconds of voiced speech and otherwise returns [60,400], with a warning.  When you process a long
        recording in chunks, or many files of one talker, call `get_f0_range()` once and pass the result.
    length : float, default = None
        Length of analysis windows in seconds.  With None it depends on the top of **f0_range**: 60 milliseconds
        for low pitched voices (top below 250 Hz), where the longer window is needed to measure subharmonics, and
        40 milliseconds otherwise, which tracks higher voices more accurately.
    step : float, default = 0.005
        Step size, of hops between analysis windows. The default is 5 milliseconds.
    shr_threshold : float, default = 0.2
        When SHR is above this value the subharmonic is taken to set the pitch, and f0 is half of the pulse
        rate.  If you find pitch halving, raise the threshold; if you find pitch doubling, lower it.
    target_time : float, default = None
        If a time value (in seconds) is given, a diagnostic figure comparable to Sun's Figure 1
        will be produced for the frame at time target_time.
    scale : bool, float or None, default = True
        Passed to `prep_audio()`.  With `True` the audio is peak-normalized to -1 dBFS before analysis, so the result does not depend on the level of the input.  (This matters for the `rms` column, which is an absolute level.)  **When a long recording is processed in chunks, scale the whole recording once with `prep_audio()` and pass `scale=None` for every chunk.**  This is required because the `rms` column is an absolute level; with `scale=True` each chunk would be scaled to its own peak, so the values would differ from chunk to chunk.

Returns
=======
    df: pandas DataFrame
        measurements at (by default) 5 msec intervals.

Note
====
The columns in the returned dataframe are for each frame of audio:
    * sec - time at the midpoint of each frame in seconds
    * f0 - estimate of the fundamental frequency in Hz.  NaN where the frame has no spectral peak to choose.
    * rms - rms amplitude, in dB, of the spectrum from 0 to fs/2
    * shr - The Subharmonic-to-Harmonic Ratio.  0 means no measurable subharmonic, and values toward 1 mean a
      subharmonic nearly as strong as the harmonics.

f0 is given for every frame, voiced or not.  `shr` has not been validated as a detector of creaky voice, and it
can be high in a perfectly regular voice (when the first candidate chosen is the pulse rate's half rather than its
quarter, which score about the same).

References
==========
    D. Hermes (1988) Measurement of pitch by subharmonic summation. `J. Acoust. Soc. Am.`, 83(1),257-264.

    X. Sun (2002) Pitch determination and voice quality analysis using subharmonic-to-harmonic ratio. `Proceedings of ICASSP2002` I-333 - I-336.

Example
=======

.. code-block:: Python

    example_file = AUDIO / 'sf3_cln.wav'
    x,fs = phon.loadsig(example_file,chansel=[0])

    df = phon.get_f0_shs(x,fs, f0_range=[60,400], target_time=2.1)   # too short to choose a range

This example shows diagnostic plots from the get_f0_shs() function. The top left panel shows the spectrum at a particular time in the audio file on a log2 scale.  The top right and bottom left panels show the sums over the even and odd multiples of each candidate, and the bottom right panel their difference, with the best candidate (green) and the one an octave above it (red).

.. figure:: images/shs.png
    :scale: 60 %
    :alt: Diagnostic plots of the log spectrum, the sums over even and odd multiples, and their difference.
    :align: center

    Diagnostic plots from get_f0_shs().


.. figure:: images/shs_pitch.png
    :scale: 35 %
    :alt: Pitch trace produced by the get_f0_shs() function.
    :align: center

    Pitch trace produced by get_f0_shs() function.

    '''
    if length is None:   # the longer window for low pitched voices
        length = 0.06 if f0_range[1] < 250 else 0.04

    ceiling = 1250       # top of the spectrum used, in Hz
    block = 1000         # frames analyzed at a time, to limit memory use

    y,fs = prep_audio(x,fs,target_fs=16000, scale=scale, verbose = False)
    y = y - np.mean(y)

    frame_length = round(length*fs)
    hop = step_samples(step, fs)
    nfft = int(2**np.ceil(np.log2(1.5*frame_length)))
    frames = util.frame(y, frame_length=frame_length, hop_length=hop, axis=0)
    window = np.hamming(frame_length)

    # a grid of equal steps on a log2 frequency axis, and weights to interpolate the spectrum onto it
    freq = rfftfreq(nfft, d=1./fs)
    last = np.searchsorted(freq, ceiling) + 1
    logf = np.log2(freq[1:last])
    spacing = logf[-1] - logf[-2]
    grid = np.arange(logf[0], logf[-1], spacing)
    below = np.clip(np.searchsorted(logf, grid) - 1, 0, len(logf)-2)
    frac = (grid - logf[below]) / (logf[below+1] - logf[below])

    # candidates are half of the pitch values in f0_range
    low = np.searchsorted(grid, np.log2(f0_range[0]/2))
    high = min(np.searchsorted(grid, np.log2(f0_range[1]/2)), len(grid)-1)
    candidates = np.arange(low, high+1)

    # even[j,c] is 1 if grid point j is an even multiple of candidate c, and odd[j,c] likewise
    even = np.zeros((len(grid), len(candidates)))
    odd = np.zeros((len(grid), len(candidates)))
    for m in range(1, int(2**(grid[-1]-grid[0])) + 2):
        j = candidates + int(round(np.log2(m)/spacing))
        inside = j < len(grid)
        (even if m % 2 == 0 else odd)[j[inside], np.flatnonzero(inside)] += 1
    difference = even - odd

    octave_from, octave_to = (int(round(np.log2(2 + d)/spacing)) for d in (-0.0625, 0.0625))

    def log_spectrum(frame_block):
        S = np.abs(rfft(window*frame_block, nfft))
        L = S[:, 1:last][:, below]*(1-frac) + S[:, 1:last][:, below+1]*frac
        return S, L - L.min(axis=1, keepdims=True)

    F0, SHR, rms = [], [], []
    for start in range(0, len(frames), block):
        S, L = log_spectrum(frames[start:start+block])
        rms.append(np.sqrt(np.sum(np.square(S), axis=-1)))
        D = L @ difference                    # rows are frames, columns are candidates
        rows = np.arange(len(D))

        first = np.argmax(D, axis=1)
        mag1 = D[rows, first]
        # the best candidate about an octave above the first one (and not above the top of the range)
        cols = first[:, None] + np.arange(octave_from, octave_to+1)
        vals = np.where(cols < len(candidates), D[rows[:, None], np.minimum(cols, len(candidates)-1)], -np.inf)
        k = np.argmax(vals, axis=1)
        second, mag2 = cols[rows, k], vals[rows, k]

        two = (mag1 > 0) & (mag2 > 0)
        with np.errstate(invalid='ignore'):
            shr = np.where(two, (mag1 - mag2)/(mag1 + mag2), 0.0)
        best = np.where(two & (shr <= shr_threshold), second, first)
        f0 = 2 * 2**grid[candidates[best]]
        f0 = np.where(f0 > f0_range[1], f0/2, f0)
        F0.append(np.where(mag1 > 0, f0, np.nan))
        SHR.append(np.where(mag1 > 0, shr, np.nan))

    F0, SHR, rms = (np.concatenate(v) for v in (F0, SHR, rms))
    rms = 20 * np.log10(np.maximum(rms, np.finfo(rms.dtype).tiny))
    ts = (np.arange(len(frames)) * hop + frame_length//2)/fs  # time axis for output

    if target_time is not None:  # ---- the diagnostic figure -------
        import matplotlib.pyplot as plt
        fn = int(np.argmin(np.abs(ts - target_time)))
        L = log_spectrum(frames[fn:fn+1])[1][0]
        Even, Odd = L @ even, L @ odd
        D = Even - Odd
        hz = 2**grid[candidates]
        fig,((ax1,ax2),(ax3,ax4)) = plt.subplots(nrows=2,ncols=2)
        ax1.plot(grid, L, color="orange")
        ax2.plot(np.log2(hz), Even, color='black')
        ax3.plot(np.log2(hz), Odd, color='black')
        ax3.plot(np.log2(hz), Even, color='black', linestyle="dotted")
        ax4.plot(np.log2(hz), D, color='blue')
        first = int(np.argmax(D))
        octave = D[first+octave_from:first+octave_to+1]
        peaks = [(first, "green")]
        if len(octave):
            peaks.append((first + octave_from + int(np.argmax(octave)), "red"))
        for i, color in peaks:
            for ax in (ax2, ax3, ax4):
                ax.axvline(np.log2(hz[i]), color=color, linestyle="dotted")
        print(f"F0={F0[fn]:0.1f}, shr={SHR[fn]:0.3f}")
        print("   candidates: " + ", ".join(f"{hz[i]:0.1f} Hz (magnitude {D[i]:0.3f})" for i, _ in peaks))

    return DataFrame({'sec': ts, 'f0': F0, 'rms':rms, 'shr': SHR})

@positive_step
def _shr_pitch(x,fs, f0_range=[64,400], length=0.04, step=0.005, shr_threshold = 0.15, top_freq = 1000, target_time=None, scale=True):
    '''An implementation of Xuejing Sun's (2002) SubHarmonic-to-Harmonic Ratio (SHR) pitch determination method.  
This method is a variant of Hermes' (1988) subharmonic summation method.  In addition to computing pitch, the 
function returns the SHR when there is a measureable subhamonic component, otherwise the value is NaN.  
Sun found that between 40% and 90% of all voiced frames (depending on the speaker) had no measurable SHR. 

The algorithm as implemented here is three times faster than the fastest of the other pitch tracking algorithms 
in `phonlab` -- (the autocorrelation pitch tracker in `phonlab.get_f0`, and the cepstral peak pitch tracker in `phonlab.CPP`.  
It produces very accurate pitch determination, if the top of the F0 pitch range is chosen appropriately for the talker.
    
Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        Sampling rate of **x**
    f0_range : an array of two numbers, default=[64,400]
        The expected range for f0.  Choose the top value deliberately for the speaker being analyzed.
    length : float, default = 0.04
        Length of analysis windows.  The default is 40 milliseconds.
    step : float, default = 0.005
        Step size, of hops between analysis windows. The default is 5 milliseconds.
    shr_threshold : float, default = 0.15
        A value which determines how sensitive the algorithm is in deciding that a subharmonic 
        component is present in the voicing spectrum. 
    top_frequency : int, default = 1000 (Hz)
        The spectrum will be limited to this top frequency
    target_time : float, default = None
        If a time value (in seconds) is given, a diagnostic figure comparable to Sun's Figure 1 
        will be produced for the frame at time target_time.

Returns
=======
    df: pandas DataFrame  
        measurements at (by default) 5 msec intervals.

Note
====
The columns in the returned dataframe are for each frame of audio:
    * sec - time at the midpoint of each frame in seconds
    * f0 - estimate of the fundamental frequency in Hz
    * shr - The Subharmonic-to-harmonic Ratio.  If the ratio is low the subharmonic energy is close to that in the harmonic spectrum.
    
References
==========
    D. Hermes (1988) Measurement of pitch by subharmonic summation. `J. Acoust. Soc. Am.`, 83(1),257-264.
    
    X. Sun (2002) Pitch determination and voice quality analysis using subharmonic-to-harmonic ratio. `Proceedings of ICASSP2002` I-333 - I-336.

Example
=======

.. code-block:: Python

    example_file = importlib.resources.files('phonlab') / 'data/example_audio/sf3_cln.wav'
    x,fs = phon.loadsig(example_file,chansel=[0])

    df = phon.shr_pitch(x,fs, f0_range=[50,300], target_time=1.33)


This example shows diagnostic plots from the shr_pitch() function. The top left panel shows the spectrum at a particular time in the audio file on a log2 scale.  The top right and bottom left panels show harmonic and subharmonic summation spectra which are used to produce the difference spectrum in the bottom right.  The maximum of the difference spectra is taken as the pitch in this frame.
 
.. figure:: images/shr.png
    :scale: 60 %
    :alt: Diagnostic plots of the log spectrum to 1000Hz, and the harmonic and subharmonic spectra, and in the bottom left panel shows the difference between them.
    :align: center  

    Diagnostic plots from shr_pitch().


.. figure:: images/shr_pitch.png
    :scale: 45 %
    :alt: Pitch trace produced by the shr_pitch() function.
    :align: center  

    Pitch trace produced by shr_pitch() function.

    '''
    y,fs = prep_audio(x,fs,target_fs=16000,scale=scale)

    frame_length = round(length*fs)
    half_frame = frame_length//2
    hop = step_samples(step, fs)

    if target_time != None:  # ---- for the diagnostic print -------
        fn = int(((target_time * fs)-half_frame)/hop) # frame number
    else:
        fn = None
    
    NFFT = int(2**(np.ceil(np.log(frame_length*(1.5))/np.log(2))))
    
    freq = rfftfreq(NFFT, d=1./fs)
    limit = np.argmin(np.abs(freq-top_freq))+1  
    freq = freq[1:limit]   # frequency values in the linear spectrum
    logf = np.log2(freq)   # frequency values in the log2 spectrum
    minbin = logf[-1] - logf[-2]  # minimum step size on the log freq scale


    ilogf = np.arange(logf[0],logf[-1],minbin)  # equal spacing on the log scale
    ifreq = 2**ilogf

    maxlogf = np.log2(f0_range[1]/2)
    minlogf = np.log2(f0_range[0]/2)
    upperbound = np.argmin(np.abs(ilogf-maxlogf))
    lowerbound = np.argmin(np.abs(ilogf-minlogf))

    N = int(top_freq/f0_range[0])  # number of harmonics to consider
    N = N - N%2                    # make sure it is an even number

    frames = util.frame(y,frame_length=frame_length, hop_length=hop,axis=0)
    nb = frames.shape[0]
    SHR = np.ones(nb) * np.nan
    F0 = np.ones(nb) * np.nan
    
    w = np.blackman(frame_length)
    S = np.abs(rfft(w*frames,NFFT))[:,1:limit]  # spectrogram below 1250Hz
    interp_function = interp1d(logf, S) 
    logS = interp_function(ilogf)
    W = 0.5 + (1/np.pi)*np.arctan(5*(ilogf-np.log2(60)))  # W function (Hermes, 1988) to damp freqs below 60
    logS = W * logS
    logS -= np.min(logS,axis=0)
    s_points = logS.shape[1]

    # 'odd' shift matrix log2(1,3,5,...), 'even' shift matrix log2(2,4,6...)
    odd_starts = np.round(np.log2(range(1,N,2))/minbin).astype(np.int16) 
    even_starts = np.round(np.log2(range(2,N+1,2))/minbin).astype(np.int16) 
    shift_mat_odd = np.zeros((nb,s_points,N//2))
    shift_mat_even = np.zeros((nb,s_points,N//2))

    for i in range(N//2):
        shift_mat_odd[:,:s_points-odd_starts[i],i] = logS[:,odd_starts[i]:]
        shift_mat_even[:,:s_points-even_starts[i],i] = logS[:,even_starts[i]:]
    Sub = np.sum(shift_mat_odd,axis=-1)
    Har = np.sum(shift_mat_even,axis=-1)
    DA = Har-Sub
    
    idx1,mag1 = _maxarg(DA[:,lowerbound:upperbound]) 
    idx1 += lowerbound

    # consider the possibility that idx1 is a subharmonic - look for harmonic peak at log2(f)+log2(1)
    step1 = round(np.log2(2 - 0.0625)/minbin) # search bounds for later, with subharmonics
    step2 = round(np.log2(2 + 0.0625)/minbin)
    lo = idx1 + step1 # where to find the possible harmonic peak
    e = idx1 + step2
    #top = min(s_points,upperbound)
    e = np.where(e>s_points,s_points,e)
    
    idx2,mag2 = np.array([_maxarg(DA[i,lo[i]:e[i]]) for i in range(nb)]).T
    idx2 = (idx2 + lo).astype(np.int16)
    
    # if start > upperbound - then idx2,mag2 are invalid - f0 = ifreq[idx1]*2, SHR = 0
    # if mag1 < 0 - then f0 = np.nan, SHR = np.nan
    # if mag2 < 0 - then f0 = ifreq[idx1]*2, SHR = 0
   
    mask = (lo<upperbound) & (mag1>0) & (mag2>0)   # constraints on calculating SHR
    SHR[mask] = (mag1[mask]-mag2[mask])/(mag1[mask]+mag2[mask])
    SHR = np.where(mag1<=0,np.nan,SHR)
    SHR = np.where(mag2<=0,0,SHR)
    F0 = np.where(mag1>0,ifreq[idx1]*2,np.nan)
    F0 = np.where(SHR<shr_threshold,ifreq[idx2]*2,F0)
    F0 = np.where(F0>f0_range[1],F0/2, F0)

    ts = (np.array(range(nb)) * hop + half_frame)/fs  # time axis for output

    if fn!=None:
        import matplotlib.pyplot as plt
        fig,((ax1,ax2),(ax3,ax4)) = plt.subplots(nrows=2,ncols=2)
        ax1.plot(ilogf,logS[fn,:],color="orange")
        ax2.plot(ilogf,Har[fn,:],color='black')
        ax3.plot(ilogf,Sub[fn,:],color='black')
        ax3.plot(ilogf,Har[fn,:],color='gray',linestyle="dotted")
        ax4.plot(ilogf,DA[fn,:],color="dodgerblue")
        ax4.axvline(ilogf[lowerbound],linestyle="dashed")
        ax4.axvline(ilogf[upperbound],linestyle="dashed")
        ax4.axvline(ilogf[idx2[fn]],color="red",linestyle="dotted")
        ax4.axvline(ilogf[idx1[fn]],color="green",linestyle="dotted")
        print(f"SHR={SHR[fn]}, F0={F0[fn]}, N={N}, lo={lo[fn]}, e={e[fn]}, upperbound = {upperbound}")
        print(f"   (idx1={ifreq[idx1[fn]]}, mag1={mag1[fn]}), (idx2={ifreq[idx2[fn]]}, mag2={mag2[fn]})")

    return DataFrame({'sec': ts, 'f0': F0, 'shr': SHR})
