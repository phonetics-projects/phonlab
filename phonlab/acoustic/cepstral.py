from ..utils.prep_audio_ import prep_audio
from ..acoustic.sgram_ import compute_sgram
import numpy as np
from librosa import util
from scipy import fft
from pandas import DataFrame
from scipy.signal import windows
from scipy.ndimage import gaussian_filter1d
from ..utils.deprecation import renamed_kwargs
from ..utils.validate import positive_step, step_samples

@renamed_kwargs(s='step', l='length')
@positive_step
def compute_cepstrogram(x,fs, dBscale=True, length= 0.04, step=0.005):
    '''Compute a `cepstrogram` of an audio signal.  Cepstral analysis was introduced by Bogert et al. (1963).  
Sounds (such as voiced vowels) that have a harmonic structure, with peaks of amplitude at integral multiples of
the fundamental frequency will have a strong peak in the cepstrum at the period of the fundamental.  The cepstrum
is computed as the spectrum of the spectrum to discover the harmonic structure of the spectrum.  

Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        Sampling rate of **x**
    dBscale : boolean, default = True
        Scale the cepstrum in dB
    length : float, default = 0.04
        Length of analysis windows.  The default is 40 milliseconds.
    step : float, default = 0.005
        Step size, of hops between analysis windows. The default is 5 milliseconds.  

Returns
=======
    quef : ndarray
        A one dimensional numpy array with Quefrency values (in ms)
    sec : ndarray
        A one dimensional numpy array with frame time points (in seconds)
    Sxx : ndarray
        A two dimensional numpy array with cepstral magnitudes at these timepoints and quefrencies.


References
==========
    B. P. Bogert, M. J. R. Healy, and J. W. Tukey, (1963) The Quefrency Alanysis [sic] of Time Series for Echoes: Cepstrum, Pseudo Autocovariance, Cross-Cepstrum and Saphe Cracking, `Proceedings of the Symposium on Time Series Analysis` (M. Rosenblatt, Ed) Chapter 15, 209-243. New York: Wiley.

    '''
    x = np.asarray(x, dtype=np.float32)  # see dtype note below
    frame_length = int(length*fs)
    hop = step_samples(step, fs)
    half_frame = round(frame_length/2)
    frame_length = half_frame * 2 + 1    # odd number in frame
    NFFT = int(2**(np.ceil(np.log(frame_length)/np.log(2))))
    quef = (np.array(range(NFFT//2))/fs *1000)  # the quefrecy axis of the cepstra (in ms)
    frames = util.frame(x,frame_length=frame_length, hop_length=hop,axis=0)

    nb = frames.shape[0]
    w = windows.hann(frame_length).astype(np.float32)

    # workers=-1 lets scipy's fft spread the (fully independent, one per frame) transforms
    # across all cores instead of computing the whole batch on a single thread
    mag = np.abs(fft.rfft(w*frames,NFFT,workers=-1))
    np.maximum(mag, np.finfo(mag.dtype).tiny, out=mag)
    Sxx = 20 * np.log10(mag)
    Sxx2 = np.abs(fft.rfft(Sxx,NFFT,workers=-1))   # spectrum of the spectrum -- cepstrum
    Ceps = Sxx2[:,:-1]
    np.maximum(Ceps, np.finfo(Ceps.dtype).tiny, out=Ceps)  # avoid log(0) below, either base
    if (dBscale):
        Ceps = 20 * np.log10(Ceps, out=Ceps)
    else:
        np.log(Ceps, out=Ceps)
        
    ts = (np.array(range(nb)) * hop + half_frame)/fs

    return(quef, ts, Ceps)

@renamed_kwargs(s='step', l='length')
@positive_step
def CPP(x,fs, target_fs = 16000, smooth=2, norm=True, dBscale=True, f0_range = [60,400], length= 0.04, step=0.005, scale=True):
    '''Measure Cepstral Peak Prominence - an acoustic measure that has been shown to be highly correlated with 
perceived breathy vocal quality (Hillenbrand & Houde, 1996).  This implementation drew inspiration and ideas from 
John Kane's cpp() matlab function in the `covarep` repository.

Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        Sampling rate of **x**
    target_fs : int, default = 16000
        Sampling rate for the analysis algorithm.
    smooth : float, default = 2
        The sigma value of a Gaussian filter that smooths the cepstrogram in both frequency and time
    norm : boolean, default = True
        Flag to request that the cepstral peak prominence be normalized for overall amplitude, using a linear fit 
        to the cepstrum and measuring the height of the peak above the fit line.
    dBscale : boolean, default = True
        Scale the cepstrum in dB
    f0_range : an array of two numbers, default=[60,400]
        The expected range for f0.
    length : float, default = 0.04
        Length of analysis windows.  The default is 40 milliseconds.
    step : float, default = 0.005
        Step size, of hops between analysis windows. The default is 5 milliseconds.  If `smooth` is non-zero the 
        `step` is ignored, and the step is 0.002 (2 milliseconds): the smoothing in time is only valid with the
        finer time resolution.
    scale : bool, float or None, default = True
        Passed to `prep_audio()`.  With `True` the audio is peak-normalized to -1 dBFS before analysis, so the result does not depend on the level of the input.  The cepstral peak prominence is somewhat level-dependent because the spectrum is zero-padded before the cepstrum is computed, and so is the `f0` estimate.  **When a long recording is processed in chunks, scale the whole recording once with `prep_audio()` and pass `scale=None` for every chunk.**  This is required because `cpp` (and, in some frames, `f0`) changes with the level of the audio; with `scale=True` each chunk would be scaled to its own peak, so the values would differ from chunk to chunk.

Returns
=======
    df: pandas DataFrame  
            measurements at `step` second intervals (every 5 msec by default, but every 2 msec if `smooth` is not 0).

Note
====
The columns in the returned dataframe are for each frame of audio:
    * sec - time at the midpoint of each frame in seconds
    * f0 - estimate of the fundamental frequency in Hz
    * cpp - cepstral peak prominence in dB

Note
====
The default parameter values are an implementation of
Hillenbrand and Houde (1996), for the measurement of breathy voice.
Lower values of cepstral peak prominence are associated with breathy
phonation, and perhaps non-modal phonation in general.  Following H&H,
the algorithm can use smoothing both across time and quefrency to
improve the identification of the cepstral peak that corresponds to
the period of the voicing fundamental.


References
==========
    J. Hillenbrand, R.A. Houde (1996) Acoustic Correlates of Breathy Vocal Quality: Dysphonic Voices and Continuous Speech. `Journal of Speech and Hearing Research`, 39, 311-321.

    B. P. Bogert, M. J. R. Healy, and J. W. Tukey, (1963) The Quefrency Alanysis [sic] of Time Series for Echoes: Cepstrum, Pseudo Autocovariance, Cross-Cepstrum and Saphe Cracking, `Proceedings of the Symposium on Time Series Analysis` (M. Rosenblatt, Ed) Chapter 15, 209-243. New York: Wiley.

Example
=======
This example plots the cepstral peak prominence in a recording of "the Soviet Union" example recording. Note the decrease in cpp during the creaky last syllable.

.. code-block:: Python

    example_file = AUDIO / 'the_soviet_union.wav'
    x,fs = phon.loadsig(example_file,chansel=[0])

    cppdf   = phon.CPP(x,fs)
    cppdf.cpp,s,_ = phon.smooth1d(cppdf.cpp,s=8,isrobust=True)  # smooth the cpp curve

    ax = phon.sgram(x,fs)[0]                   # draw the spectrogram
    ax2 = ax.twinx()
    ax2.plot(cppdf.sec, cppdf.cpp, 'r.')       # add the smoothed cpp curve
    plt.ylabel("Cepstral Peak Prominence (dB)")
    
.. figure:: images/cpp.png
    :scale: 40 %
    :alt: Spectrogram, with cepstral peak prominence curve overlaid.
    :align: center

    '''
    y,fs = prep_audio(x, fs, target_fs=target_fs, 
                      preemph=0.0, scale=scale, verbose=False)  # resample to 16kHz

    if smooth: step = 0.002  # faster framerate if smoothed

    quef, sec, Sxx = compute_cepstrogram(y, fs, dBscale, length, step)
    
    if smooth:
        # Equivalent to gaussian_filter(Sxx, sigma=smooth, truncate=3), but ~20% faster: Sxx has
        # far more frames than quefrency bins, and gaussian_filter's fixed axis order runs its
        # expensive large-axis pass over that axis while it has a large stride (each step jumps
        # a full row), which is slow regardless of array size. Filtering the small, already
        # -contiguous quefrency axis first, then transposing so the large axis is contiguous for
        # its own pass, keeps both 1D passes on a contiguous axis. A Gaussian filter is
        # separable, so pass order doesn't change the result (beyond float32 rounding noise).
        Sxx = gaussian_filter1d(Sxx, sigma=smooth, truncate=3, axis=1)
        Sxx = np.ascontiguousarray(Sxx.T)
        Sxx = gaussian_filter1d(Sxx, sigma=smooth, truncate=3, axis=1)
        Sxx = Sxx.T

    # NaN can still reach here (e.g. prep_audio's peak-normalization divides by zero on a fully
    # silent signal), but +-inf can't any more now that compute_cepstrogram() clamps away from
    # zero before every log -- so check only for NaN, and skip the write entirely on the (usual)
    # case where there isn't one, instead of np.nan_to_num()'s unconditional full-array copy
    # plus separate isnan/isposinf/isneginf passes.
    nan_mask = np.isnan(Sxx)
    if nan_mask.any():
        Sxx[nan_mask] = 0.0

    sT = int(np.round(fs/f0_range[1]))  # the shortest expected pitch period
    lT = int(np.round(fs/f0_range[0])) # the longest expected pitch period
    
    cp = np.argmax(Sxx[:,sT:lT],axis=-1) + sT
    cpp = np.max(Sxx[:,sT:lT],axis=-1)
    f0 = 1/(cp/fs)

    if norm:
        # hard coding here the range for the linear regression CPP normalization
        sT = int(np.round(fs/500)) # was [300,60] in Hillenbrand & Houde
        lT = int(np.round(fs/50)) # was [300,60] in Hillenbrand & Houde
        xr = np.arange(sT,lT)  # quefrency-index axis shared by every frame's regression line
        yr = Sxx[:,sT:lT]      # one row per frame, fit against xr

        # closed-form OLS, vectorized across frames since xr is shared:
        # slope_i = cov(xr, yr[i]) / var(xr), intercept_i = mean(yr[i]) - slope_i * mean(xr)
        xbar = xr.mean()
        xc = xr - xbar
        sxx = np.sum(xc**2)
        slope = (yr @ xc) / sxx
        intercept = yr.mean(axis=1) - slope * xbar

        p = intercept + slope * cp  # each frame's own fit line evaluated at its own peak location (cp)
        cpp = cpp-p
            
    return DataFrame({'sec': sec, 'f0':f0, 'cpp':cpp})


def _lifter_envelope(C, theta, chunk=2048):
    '''Evaluate cepstrally smoothed log spectra at the angular frequencies `theta`.

`C` holds the low-quefrency cepstral coefficients c[0..lift] (one column per frame).  Keeping c[0..lift-1] and the
mirrored tail c[lift..1] of the cepstrum and transforming back to the frequency domain is a cosine series

    E(theta) = c[0] + 2 * sum_{q=1}^{lift-1} c[q] cos(q theta) + c[lift] cos(lift theta)

so it can be evaluated directly at any frequencies of interest (theta = 2 pi f / fs, in radians per sample) with one
small matrix product, without computing a full-length FFT of the liftered cepstrum for every frame.
'''
    nl = C.shape[0] - 1
    q = np.arange(nl + 1)[:, None]
    w = np.full((nl + 1, 1), 2.0)
    w[0] = 1.0
    w[nl] = 1.0
    basis = (w * np.cos(q * np.asarray(theta)[None, :])).T      # (n_theta, lift+1)
    out = np.empty((len(theta), C.shape[1]), dtype=C.dtype)
    for a in range(0, C.shape[1], chunk):                         # limit the size of temporaries
        out[:, a:a + chunk] = basis @ C[:, a:a + chunk]
    return out


def _lift_samples(lift, fs, ncep):
    '''Convert a lifter cutoff from seconds to samples and check that it can be used with a cepstrum of `ncep` points.'''
    nl = int(lift * fs)
    if not 1 <= nl < ncep:
        raise ValueError(f"lift = {lift} s is {nl} samples at fs = {fs} Hz; it must be between 1 and {ncep - 1} samples")
    return nl


def _cepstral_smooth_band(Sxx, fs, lift, freqs, chunk=2048):
    '''Cepstrally smoothed spectra of the dB spectrogram `Sxx`, evaluated only at the frequencies `freqs` (Hz).

This computes the same smoothed spectra as `cepstral_smooth()` but only at the requested frequencies.  A
frequency band that is a small part of the spectrum is much cheaper than the full smoothed spectrogram,
and the result does not depend on the number of points in the FFT that produced `Sxx`.  The frames are
processed in chunks, because only the lowest `lift` points of each (long) cepstrum are kept.
'''
    ncep = 2 * (Sxx.shape[0] - 1)
    nl = _lift_samples(lift, fs, ncep)
    theta = 2 * np.pi * np.asarray(freqs) / fs
    out = np.empty((len(theta), Sxx.shape[1]), dtype=Sxx.dtype)
    for a in range(0, Sxx.shape[1], chunk):
        C = fft.irfft(Sxx[:, a:a + chunk], axis=0, workers=-1)[:nl + 1]
        out[:, a:a + chunk] = _lifter_envelope(C, theta)
    return out


def _smooth_sgram(Sxx, fs, lift):
    '''Cepstrally smooth a dB spectrogram `Sxx` (frequency by time) made by compute_sgram().  Returns the frequency
axis, the smoothed spectra and the cepstra (freqE, Exx, Cxx), as documented for `cepstral_smooth()`.'''
    Cxx = fft.irfft(Sxx, axis=0, workers=-1)   # cepstrogram, all frames in one batched call spread over all cores
    nbins = Cxx.shape[0]
    nl = _lift_samples(lift, fs, nbins)         # lift value in samples (from seconds)
    # Lifter: keep only quefrencies shorter than `lift`, and return to the frequency axis.  The mirrored
    # cepstrum has 2*nbins-1 points, so bin k of the smoothed spectrum is at angle 2 pi k/(2 nbins-1).
    # Because only `lift` coefficients survive, this is evaluated directly (see _lifter_envelope()).
    Exx = _lifter_envelope(Cxx[:nl + 1], 2*np.pi*np.arange(nbins)/(2*nbins - 1))
    # Bin k of the smoothed spectrum is at the angle 2 pi k/(2 nbins-1) (see above), which is the frequency
    # k*fs/(2 nbins-1).  (The first bin is at 0 Hz and the last one just below the Nyquist frequency.  Before 0.2.0
    # the axis was shifted up by one bin, (k+1)*fs/(2 nbins), so it was off by up to 1 Hz.)
    freqE = np.arange(nbins)*fs/(2*nbins - 1)                                      # frequency axis
    return freqE, Exx, Cxx


@renamed_kwargs(s='step', l='length', preemphasis='preemph')
@positive_step
def cepstral_smooth(x, fs, tf=5000, step=0.005, length=0.04, preemph=0.0, lift=0.003, scale=True):
    '''Smooth spectra by cepstral 'liftering' to remove the periodic source, leaving only the overall spectral envelope shape. 
The implementation here borrows heavily from Seonju Kim's repository (https://github.com/hwang9u/pyceps).  

Parameters
==========
    x : ndarray
        A one-dimensional array of audio samples
    fs : int
        Sampling rate of **x**
    tf : int, default = 5000
        The top frequency (in Hz) of the smoothed spectrum.  The audio will be resampled to the sampling rate `tf` * 2.
    step : float, default = 0.005
        Step size, of hops between analysis windows. The default is 5 milliseconds.  
    length : float, default = 0.04
        Length of analysis windows.  The default is 40 milliseconds.  The windows are zero padded to 2**13 points
        for the FFT (see `compute_sgram()`), which sets the number of points of the quefrency and frequency axes.
    lift : float, default = 0.003
        The filtering coefficient (in seconds).  Components that have a period longer than the `lift` value will be 
        removed from the signal.  The default value of 3 ms means that cepstral components lower than 333Hz will be
        removed.  Smaller values of this parameter lead to more smoothing, and larger values lead to less spectral 
        smoothing.
    scale : bool, float or None, default = True
        Passed to `prep_audio()`.  With `True` the audio is peak-normalized to -1 dBFS before analysis, so the result does not depend on the level of the input.  The `Exx` and `Sxx` levels are absolute dB values, so they shift with the level of the audio.  **When a long recording is processed in chunks, scale the whole recording once with `prep_audio()` and pass `scale=None` for every chunk.**  This is required because `Exx` and `Sxx` are absolute levels (dB); with `scale=True` each chunk would be scaled to its own peak, so the values would differ from chunk to chunk.

Returns
=======
    sec : ndarray
        A one dimensional numpy array with frame time points (in seconds)
    freqE : ndarray
        A one dimensional numpy array with frequency values (in Hz) for the smoothed spectral envelope, Exx.  The
        envelope has twice as many points as the raw spectrum, Sxx, from 0 Hz to just below the Nyquist frequency.
    Exx : ndarray
        A two dimensional numpy array with cepstrally smoothed spectral magnitudes at these timepoints and frequencies.  The spectrum at time point `i` is found at Exx[:,i].
    freqS : ndarray
        The frequency axis for the raw spectral array, Sxx.
    Sxx : ndarray
        A two dimensional numpy array with raw spectral magnitudes, before smoothing.  A narrow band spectrogram.
    quef : ndarray
        A one dimensional numpy array with quefrency values (in ms) corresponding to axis 0 of the cepstra array, Cxx.
    Cxx : ndarray
        A two dimensional numpy array of cepstra at the time points in sec.


References
==========
    B. P. Bogert, M. J. R. Healy, and J. W. Tukey, (1963) The Quefrency Alanysis [sic] of Time Series for Echoes: Cepstrum, Pseudo Autocovariance, Cross-Cepstrum and Saphe Cracking, `Proceedings of the Symposium on Time Series Analysis` (M. Rosenblatt, Ed) Chapter 15, 209-243. New York: Wiley.

.. code-block:: Python

    import matplotlib.pyplot as plt

    audio_dir = importlib.resources.files('phonlab') / 'data' / 'example_audio'
    example_file = audio_dir / 'sf3_cln.wav'
        
    x,fs = phon.loadsig(example_file,chansel=[0])

    ts, freqE, Exx, freqS, Sxx, quef, Cxx = phon.cepstral_smooth(x, fs, lift=0.0022)

    # ------ plot spectra at a particular time point -------

    slice_time = 1.4
    i = np.argmin(np.abs(ts-slice_time))  # find the index of the spectral slice

    plt.plot(freqE,Exx[:,i], color='blue')
    plt.plot(freqS,Sxx[:,i],alpha=0.2,color='gray')


.. figure:: images/cepstral_smooth.png
    :scale: 50 %
    :alt: A cepstrally smoothed spectrum taken at time 1.4 in file sf3_cln.wav
    :align: center

    A cepstrally smoothed spectrum taken at time 1.4 in file sf3_cln.wav, in comparison with the unsmoothed FFT spectrum.

    '''
    target_fs = int(tf*2)
    
    x,fs = prep_audio(x, fs, target_fs=target_fs, 
                      preemph=preemph, scale=scale, verbose=False) 

    ts,freqS,Sxx = compute_sgram(x,fs,length,step)
                              
    freqE, Exx, Cxx = _smooth_sgram(Sxx, fs, lift)
    quef = np.arange(Cxx.shape[0])/fs*1000   # in ms, as in compute_cepstrogram()

    return ts, freqE, Exx, freqS, Sxx, quef, Cxx
