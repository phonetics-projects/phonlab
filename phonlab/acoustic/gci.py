import numpy as np
from scipy.signal import windows, filtfilt, buttord, butter, sosfiltfilt, argrelmax, argrelmin, find_peaks
from pandas import DataFrame
from ..utils.prep_audio_ import prep_audio
from ..acoustic.lpc_residual import lpcresidual
from ..acoustic.median_f0_ import get_medianF0

DEFAULT_F0MEDIAN = 170   # used when f0median is not given and too little voicing is found in the audio
MIN_VOICED_FRAMES = 40   # 0.2 s of voiced frames are needed to estimate f0median


def get_mbs(x,fs, f0median, width = 1.4):
    ''' filter with a blackman window, to smooth glottal pulses to something more sinusoidal.

    width is the size of the window in number of glottal pulses.  Drugman and Dutoit used 1.75,
    1.4 seems to be better for higher pitched voices without harming performance with lower 
    voices.

    The smoothed signal is then highpass filtered to remove low frequency drift.  The passband
    edge is 50 Hz (stopband edge 30 Hz) for f0median >= 100 Hz.  For lower f0median the
    passband edge is f0median/2 (stopband edge 0.3*f0median), so that the fundamental of
    the mean-based signal is not removed for very low pitched voices (e.g. elephant rumbles
    with F0 < 20 Hz).

    TO DO: What about using F0 trajectory rather than a single median?  This would mean 
    having a time series of windows w with length determined frame by frame.   
    '''
    
    # calculate the MeanBased Signal - smooth with a window that is 1.4 glottal pulses wide
    t0mean = round(fs/f0median)  # expected number of samples per glottal cycle
    halfL = round((0.5*width)*t0mean)     # using a factor of 1.4 (0.7*2) instead of 1.75
    w = windows.blackman(2*halfL +1)  # the length of the smoothing filter is critical
    mbs = filtfilt(w,1,x)  # smooth audio with blackman window, for mean-based signal

    # remove lowfrequency oscillation in the mbs. The passband edge is 50 Hz, or f0median/2
    # if that is lower, so the fundamental of the mbs survives for very low f0 (< 100 Hz).
    # For f0median >= 100 this is the same 50/30 Hz filter that was used previously.
    passband = min(50.0, 0.5*f0median)
    stopband = 0.6*passband
    n,Wp = buttord(passband,stopband,3,60,fs=fs)
    sos = butter(n, Wp, 'hp', output='sos',fs=fs)
    mbs = sosfiltfilt(sos, mbs)  # highpass filter the mean-based signal
    mbs = mbs/np.max(np.abs(mbs))

    return mbs

# GCI function

def gci(x,fs,f0median=None, target_fs = 16000, order=None, cthresh=0.0, gain='speech', scale=True, fix_polarity=True, normalize=True, ratioGCI=None, f0_range=[63, 400]):
    '''Identify glottal closure instants (GCI).  This function is based on the `sedreams` function (the "SEDREAMS" algorithm of Drugman & Dutoit, 2009) 
that was published as a Matlab function in the COVAREP repository (Degottex et al., 2014).  (It was called `gci_sedreams()` before version 0.2.0.)   The function also returns f0 and vocal jitter 
based on the derived GCI estimates.  Two parameters are given here which were not a part of the original 
implementation.  Based on a comment in D&D (2009), the function includes a process to choose different LPC 
orders for different f0medians.  

    .. code-block:: Python

        low_order = int(fs/1000) + 2  # at 16kHz sampling this is 18

        if order==None:
            if f0median<190: order = low_order
            elif f0median<250: order = low_order-2
            elif f0median<300: order = low_order-4
            else: order = low_order-6

If you don't explicitly specify an LPC order one will be chosen for you.  This differs from D&D in that 
they just used order=18 for everything.  This doesn't seem to change much in the operation of this function.

The other additional parameter is a threshold for peaks in the residual function. Changing this parameter 
changes the output of the function quite a lot.  The algorithm looks for a peak in a temporal span 
of the residual in each presumed glottal cycle and reports the location of that peak 
as the location of the glottal closing instant, and height of the peak as the SOE (strength of excitation).  
With the **cthresh** parameter the user is given the option of disregarding intervals that have 
weak evidence of a glottal closure.  D&D used cthresh=0, resulting
in a lot of apparent jitter in regions where the actual f0 is much lower than f0median.  If you add a threshold, the algorithm rejects candidate GCIs for which there is weak evidence of glottal closure.  This may be a mistake for breathy voice.  Further testing is needed.

Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        sampling rate of **x**
    f0median : float, default = None
        The median of the fundamental frequency of voicing in **x**.  By default (`None`) it is estimated from the audio with `get_medianF0()`: the median of the `get_f0()` values in the frames that `VAD()` finds to be voiced, or 170 Hz if there is less than 0.2 s of voicing.  The value that was used is given in `df.attrs['f0median']`.  It sets the length of the window used to smooth the signal into the "mean based signal", the order of the LPC analysis, and (when it is below 100 Hz) the cutoff frequency of the highpass filter applied to the mean based signal.  A wrong value loses closure instants.  For voices outside 63-400 Hz, such as elephant rumbles, give it or set **f0_range**.  When a long recording is analyzed in chunks, give the same value for every chunk (for example `df.attrs['f0median']` of a representative stretch).
    target_fs : int, default=16000
        the sampling rate of the returned residual and mbs waveforms.
    order : int, default = None
        By default the order used in LPC analysis (to calculate the LPC residual signal) is based on the values of target_fs and F0median.  Drugman & Dutoit (2009) used order=18.
    cthresh: float, default = 0.1
        A peak in the LPC residual must be greater than this threshold value to be considered a glottal closure instant.  With the default `normalize=True` the residual is amplitude normalized to the range [0,1], so 0.1 is 10% of the amplitude range.  With `normalize=False` the threshold is in the units of the audio after it has been scaled by `prep_audio()` (see `normalize`).
    gain: string {'speech', None}, default = 'speech'
        How the level of each frame of the LPC residual is set (see the `gain` parameter of `lpcresidual()`).
        The default, 'speech', is as in the COVAREP function: the level of the residual follows the level of the
        speech, so the heights of the residual peaks (and so `soe` and `shimmer`) are comparable across frames.
        With `None` the residual is the plain prediction error, as it was before version 0.2.0.
    scale : bool, float or None, default = True
        Passed to `prep_audio()`.  With `True` the audio is peak-normalized to -1 dBFS before analysis, so the result does not depend on the level of the input.  (It is passed to `lpcresidual()` as well.)  **When a long recording is processed in chunks, scale the whole recording once with `prep_audio()` and pass `scale=None` for every chunk.**  This is required because with `normalize=False` `soe` (and `cthresh`) are in the units of the scaled audio; with `scale=True` each chunk would be scaled to its own peak, so the values would differ from chunk to chunk.
    fix_polarity : bool, default = True
        Passed to `prep_audio()`.  With `True` the audio is inverted, if its polarity appears to be inverted, before both the mean based signal and the LPC residual are computed from it (`gci()` expects positive air pressure to be a positive sample value, and finds instants much less accurately in an inverted recording).  The decision is made on the audio that is passed in.  When a long recording is analyzed in chunks, set the polarity of the whole recording once (`prep_audio(..., fix_polarity=True)`) and pass `fix_polarity=False` for each chunk.
    normalize : bool, default = True
        Passed to `lpcresidual()`.  With `True` the LPC residual is divided by its largest absolute value, so that the heights of its peaks (`soe`), and the `cthresh` threshold, are relative to the loudest peak in **x**.  That peak depends on which part of a recording is passed in.  With `False` the residual keeps its level, which is proportional to the level of the audio (with `gain='speech'` it is matched to the level of the speech in each frame), so `soe` is in the units of the audio after scaling, and `cthresh` is in those units too.  (With audio peak-normalized to -1 dBFS the residual peaks are about 1.1 to 1.7 times larger than the audio peak, depending on the recording.)  When a long recording is analyzed in chunks, scale and set the polarity of the whole recording once with `prep_audio()`, then use `scale=None`, `fix_polarity=False` and `normalize=False` for each chunk: the instants and `soe` are then the same as for the whole recording.  The estimate of where the instants fall in each cycle of the mean based signal uses the residual peaks that are above 30% of the largest peak, whatever the level, so it does not depend on `normalize`.  `shimmer` is a ratio of `soe` values, so it is the same either way.
    ratioGCI : float between 0 and 1, default = None
        Where each glottal closure instant is expected to fall within its cycle of the mean based signal, as a proportion of the way from a valley of the signal to the next peak.  The search for the instant in each cycle is a window of 0.3 of a cycle on either side of this position.  By default (`None`) the position is estimated from the audio in **x**, as the median position of the larger peaks of the LPC residual (those above 30% of the largest), or 0.5 if there are none.  The estimate that was used is given in `df.attrs['ratioGCI']` (a float).  When a long recording is analyzed in chunks, the estimate for each chunk is slightly different, and for chunks shorter than about 30 s this moves some of the instants by a few samples.  To get the same instants as for the whole recording, estimate it once (with `gci()` of the whole recording, or of a representative stretch of it, and then `df.attrs['ratioGCI']`) and pass that value for every chunk.

    f0_range : list of two numbers, default = [63, 400]
        The lowest and highest f0 to consider when **f0median** is estimated (passed to `get_medianF0()`).  It is not used when **f0median** is given.

Returns
=======
    df : pandas DataFrame
        See the note below
    mbs : ndarray
        A waveform the same length as the input **x** containing the "Mean Based Signal"
    resid : ndarray
        A waveform the same length as the input **x** containing the LPC residual signal.

Note
====
The columns in the returned DataFrame are:
    * sec - the time points (in seconds) of each glottal closure instant. These are the GCI times.
    * f0 - pitch of voicing, which is `1/t`, where `t` is the glottal period - the duration between adjacent GCI times.
    * jitter - the relative discrepancy between adjacent glottal period durations (call them t1 and t2). The value is calculated as `j = 2 * |0.5 - t1/(t1+t2)|`. This results in values on a scale from 0 (adjacent periods (t) are equal in duration), to 1 (the theoretical limit of jitter).  A value of 0.5 means that t1 is twice (or 1/2) as long as t2.  This corresponds to 1/2 of Praat's "local jitter" measurement (which is scaled from 0 to 2).
    * soe - strength of excitation (SOE) is the height of the LPC residual peak for each GCI
    * shimmer - relative discrepancy between adjacent glottal SOE, measured in dB with the formula: shimmer = 20*log10(soe[i+1]/soe[i])

References
==========
    T. Drugman, T. Dutoit (2009) Glottal Closure and Opening Instant Detection from Speech Signals, Interspeech09, Brighton, U.K.

    G. Degottex, J. Kane, T. Drugman, T. Raitio, S. Scherer (2014) COVAREP - A collaborative voice analysis repository for speech technologies. ICASSP 2014, Florence, Italy.

    T. Drugman, M. Thomas, J. Gudnason, P. Naylor, T. Dutoit (2012) Detection of Glottal Closure Instants from Speech Signals: a Quantitative Review, IEEE Transactions on Audio, Speech and Language Processing, vol. 20, Issue 3, pp. 994-1006.


Example
=======

The example here shows glottal closure instants for a small 40 millisecond window in one of the example audio files.

    .. code-block:: Python
    
        example_file = importlib.resources.files('phonlab') / 'data/example_audio/im_twelve.wav'
        x,fs = phon.loadsig(example_file, fs=16000,chansel=[0])
        f0med = phon.get_medianF0(x,fs)

        gci_df, mbs,resid = phon.gci(x,fs,f0med, cthresh = 0.01)

        times = np.array(range(len(x)))/fs  # construct a time axis for plotting
        start = 1.8                         # choose a chunk
        end = start+0.04
        s = int(start*fs)
        e = int(end*fs)
        plt.plot(times[s:e], x[s:e]+0.75)   # plot the sound wave (centered on y = 0.75)
        plt.plot(times[s:e], mbs[s:e])      # the meanbased signal
        plt.plot(times[s:e], resid[s:e],'c-')  # the lpc residual
        plt.vlines(np.ma.masked_outside(gci_df.sec, start,end),0.4,1.1,color='red')
        plt.axhline(0.1)   
        plt.axhline(-0.1)

The figure here shows the derived waves used in finding GCIs.  In the top trace, the sound wave is shown in blue and the glottal closure instants (GCIs) are shown with red vertical lines.  In the bottom trace, the mean-based signal is shown in orange and the LPC residual is in cyan.  Horizontal lines show the threshold (cthresh=0.1) for considering a peak in the residual to be a possible GCI.


    .. figure:: images/gci.png
       :scale: 50 %
       :alt: Results of the above code showing the derived waves used in finding GCIs.
       :align: center

       
    '''
    
    y,fs = prep_audio(x,fs,target_fs,preemph=0,
                      fix_polarity=fix_polarity,
                      scale=scale, verbose=False)

    if f0median is None:
        f0median = get_medianF0(y, fs, f0_range=f0_range,
                                min_frames=MIN_VOICED_FRAMES, default=DEFAULT_F0MEDIAN)

    # ========================
    # 1. get the mean based signal and find peaks and valleys in it
    
    mbs = get_mbs(y,fs,f0median)

    # get the locations of the peaks and valleys in the mbs
    imax = argrelmax(mbs)[0]  # find peaks in the mean-based signal
    imin = argrelmin(mbs)[0]  # and valleys
    while imax[0]<imin[0]:  # insure that sequences of max and min are as expected.
        imax = np.delete(imax,0)
    while imin[-1]>imax[-1]:
        imin = np.delete(imin,-1)

    # =======================
    # 2. calculate the lpc residual signal
    
    low_order = int(fs/1000) + 2

    if order==None:
        if f0median<190: order = low_order
        elif f0median<250: order = low_order-2
        elif f0median<300: order = low_order-4
        else: order = low_order-6
            

    resid,fs = lpcresidual(y,fs,target_fs, order = order, length=0.025, gain=gain, scale=scale,
                           fix_polarity=False, normalize=normalize)
    
    # ========================
    # 3. set an expectation for the median relative postion of the GCI in the MBS
    
    # get some big residual peaks -- to estimate location of the GCI in the MBS
    # (30% of the largest peak: with the default normalize=True the residual's largest peak is 1, and with
    #  normalize=False the threshold must still not depend on the level of the audio)
    if ratioGCI is None:
        rp,_ = find_peaks(resid,height=0.3*np.max(np.abs(resid)))
        relpos = np.empty(0)

        for k in range(len(rp)):
            q = np.argmin(np.fabs(imin-rp[k]))
            if mbs[imax[q]]>0.3:
                rel = (rp[k] - imin[q])/(imax[q] - imin[q])
                if rel>0 and rel < 1: 
                    relpos = np.append(relpos,rel)
        if len(relpos)==0:
            ratioGCI = 0.5
        else:
            ratioGCI = np.median(relpos)  # an expectation of the location of the GCI
    elif not (0 < ratioGCI < 1):
        raise ValueError(f"gci(): ratioGCI must be between 0 and 1, not {ratioGCI!r}")

    # =========================
    # 4. Find the glottal closure instants (GCI) - peaks in the residual
    
    gci = np.full(len(imin),np.nan)  # initialize with nan values
    soe = np.full(len(imin),np.nan)  # initialize with nan values

    idx = 0
    for k in range(len(imin)):
        t = imax[k] - imin[k]
        start = imin[k] + round((ratioGCI - 0.3)*t)  # back a bit
        if start < 1: start = 1
        if start > len(resid): break
        stop = imin[k] + round((ratioGCI + 0.3)*t)  # forward a bit
        if stop > len(resid): stop = len(resid)
        if start >= stop: continue  # window is empty (can happen for the last GCI near the end of the signal)
        peak_resid = np.max(resid[start:stop])
        if peak_resid > cthresh:  # threshold to posit glottal closure
            i = np.argmax(resid[start:stop])
            soe[k] = peak_resid  # strength of excitation = height of residual peak
            gci[k] = start + i
    soe = soe[~np.isnan(soe)]
    gci = gci[~np.isnan(gci)]  # remove rows that didn't get filled
    gci = (gci)/fs

    # ==========================
    # 5. Measure F0 from the list of GCI
    
    t1 = gci[1:]-gci[:-1]  # duration between adjacent GCI
    t1 = np.pad(t1,(0,1),mode='edge')  # repeat the last one
    f0 = 1/t1  # should filter this to f0 values in a range

    # ==========================
    # 6. Measure jitter of adjacent periods
    #      0 = identical adjacent periods, 1 = one is twice as long as the other

    t2 = gci[2:]-gci[:-2] # duration between intervals of 2 GCI
    t2 = np.pad(t2,(0,2),mode='edge') # repeat the last two
    jitter = 2 * np.fabs(0.5 - (t1/t2)) 
    
    # ==========================
    # 7. Shimmer
    #     amplitude difference between adjacent pulses (in dB).
    shimmer = 20*np.log10(soe[1:]/soe[:-1]) 
    shimmer = np.pad(shimmer,(1,0),mode='edge')  # repeat the first one
    
    df = DataFrame({'sec': gci, 'f0':f0, 'jitter':jitter, 'soe':soe, 'shimmer':shimmer})
    df.attrs['ratioGCI'] = float(ratioGCI)  # the value that was used (see the ratioGCI parameter)
    df.attrs['f0median'] = float(f0median)
    
    return df,mbs,resid


def gci_sedreams(*args, **kwargs):
    """Deprecated name of `gci()`."""
    import warnings
    warnings.warn("gci_sedreams() has been renamed gci(). The name gci_sedreams() still works for now, but is "
                  "deprecated and will be removed in a future release.", FutureWarning, stacklevel=2)
    return gci(*args, **kwargs)
