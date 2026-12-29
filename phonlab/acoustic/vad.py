import numpy as np
from scipy.signal import butter, sosfiltfilt

from .amp_env import amplitude_envelope
from .cepstral import CPP
from ..utils.prep_audio_ import prep_audio
from ..utils.validate import positive_step

# Low frequency band (Hz) whose amplitude envelope is a predictor of voicing, and the logistic
# regression coefficients of the voicing decision.  Both were fit by examples/train_vad.py against
# EGG-derived voicing.
AMP_BAND = (80, 800)
# All of the measurements are made on audio at this sampling rate.
ANALYSIS_FS = 8000
VAD_COEFS = {'intercept': -1.911, 'amp': 0.2676, 'cpp': 0.2029}
# A frame whose periodicity (see `periodicity()`) is not above this is not voiced, however loud it is.  Noise
# scores about 0.4, voiced speech about 0.95 (measured on recordings with EGG).
MIN_PERIODICITY = 0.55


def periodicity(y, fs, sec, f0_range=[63, 400]):
    """How nearly the low frequency part of `y` repeats itself, at times `sec`: a number from 0 to 1.

    This is the highest peak, at lags from 1/f0_range[1] to 1/f0_range[0], of the autocorrelation of 40 ms
    frames (longer for very low `f0_range`) of the signal below 900 Hz, divided by the autocorrelation at lag
    zero and corrected for the taper of the window.  It does not depend on the level of the signal.
    """
    y, fs_in = prep_audio(y, fs, target_fs=ANALYSIS_FS, scale=None, add_tiny_noise=False, verbose=False)
    sos = butter(4, [min(60, 0.95 * f0_range[0]), 900], fs=fs_in, btype='bandpass', output='sos')
    y = sosfiltfilt(sos, y, padlen=min(27, len(y) - 1))
    n = int(fs_in * max(0.04, 2.5 / f0_range[0]))
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    window = np.hanning(n)
    lo, hi = int(fs_in / f0_range[1]), int(fs_in / f0_range[0])
    wac = np.fft.irfft(np.abs(np.fft.rfft(window, nfft)) ** 2)
    taper = wac[lo:hi] / wac[0]

    padded = np.concatenate([np.zeros(n // 2), y, np.zeros(n)])
    starts = np.minimum((np.asarray(sec) * fs_in).astype(int), len(y) - 1)
    result = np.zeros(len(starts))
    for a in range(0, len(starts), 2048):   # in blocks, to limit the memory used for long recordings
        frames = padded[starts[a:a + 2048, None] + np.arange(n)]
        frames = (frames - frames.mean(axis=1, keepdims=True)) * window
        ac = np.fft.irfft(np.abs(np.fft.rfft(frames, nfft)) ** 2)
        r = ac[:, lo:hi] / np.maximum(ac[:, :1], 1e-20) / taper
        result[a:a + 2048] = r.max(axis=1)
    return np.clip(result, 0, 1)


def band_db(x, fs, sec, bounds, target_fs=ANALYSIS_FS, scale=True):
    """Amplitude envelope level (dB) in the band `bounds` = (low edge, high edge) in Hz, at times `sec`.

    The envelope (from `amplitude_envelope()`, of peak-normalized audio unless `scale=None`) is floored at -80 dB re its peak
    (and never below -200 dB, so that a silent signal gives a finite value).  With `scale=None` the floor is
    instead the absolute level -80 dB re full scale, so that the same audio gives the same values whatever chunk
    of a longer recording it is analyzed in.
    """
    env, fs_env = amplitude_envelope(x, fs, bounds=list(bounds), target_fs=target_fs, scale=scale)
    return _level_db(env, fs_env, sec, relative=scale is not None)


def _level_db(env, fs_env, sec, relative):
    """The envelope in dB at times `sec`, floored as described in `band_db()`."""
    floor = max(np.max(env) * 1e-4, 1e-10) if relative else 1e-4
    db = 20 * np.log10(np.maximum(env, floor))
    return db[np.minimum((np.asarray(sec) * fs_env).astype(int), len(db) - 1)]


@positive_step
def vad_features(y, fs, f0_range=[63, 400], step=0.005, scale=True):
    """Measure what `VAD()` uses: `cpp` (from `CPP()`), `amp` (from `band_db()`) and `per` (from `periodicity()`).

    The dataframe from `CPP()` (columns `sec`, `f0` and `cpp`) gets `amp` and `per` columns measured at the same
    times.  `CPP()` is called without smoothing (smooth=0), which costs about a quarter as much as the
    default and predicts voicing as well (see examples/compare_cpp_smooth.py).  Its frames are `step`
    seconds apart, rather than the 2 ms that smoothing would give.
    """
    # resample and scale once; the three measurements use the same audio
    x, fs_x = prep_audio(y, fs, target_fs=ANALYSIS_FS, preemph=0, scale=scale, verbose=False)
    df = CPP(x, fs_x, target_fs=fs_x, norm=False, smooth=0, step=step, f0_range=list(f0_range), scale=None)
    env, fs_env = amplitude_envelope(x, fs_x, bounds=list(AMP_BAND), target_fs=fs_x, scale=None)
    df['amp'] = _level_db(env, fs_env, df['sec'], relative=scale is not None)
    df['per'] = periodicity(x, fs_x, df['sec'], f0_range=f0_range)
    return df


@positive_step
def VAD(y, fs, f0_range=[63, 400], step=0.005, threshold=0.8, scale=True):
    """Voice activity detection: the probability that each frame of audio is voiced.

    The voicing decision is a logistic regression on two measurements made in each frame: the level of
    the amplitude envelope in a low frequency band (80-800 Hz), and cepstral peak prominence
    (a measure of periodicity in speech). The coefficients were trained against EGG voicing by
    `examples/train_vad.py`.  All measurements are made on the audio resampled to 8 kHz.  In addition, an
    autocorrelation periodocicy threshold is also imposed; any frame with autocorrelation less than 0.55
    is classified as voiceless.

    At the default threshold, on 100 recordings with EGG that were not used in training, VAD() agreed with
    egg_to_oq() on 99.5% of the unvoiced frames and 81% of the voiced frames.  On the FDA evaluation database,
    a different language and recording setup, the figures were 98.9% and 84%.

    Parameters
    ==========
        y : ndarray
            A one-dimensional array of audio samples
        fs : int
            Sampling rate of **y**
        f0_range : list of two integers, default = [63,400]
            The lowest and highest values to consider in pitch tracking.
        step : float, default = 0.005
            "Hop" interval between successive analysis windows (seconds).
        threshold : float (0-1), default = 0.8
            Frames that have a value of **probv** greater than this will have
            **voiced** = True,  
        scale : bool, float or None, default = True
            Passed to `prep_audio()`.  The algorithm was trained on audio that was
            peak-normalized to -1 dBFS (the default value when `scale=True`).  When a long recording
            is analyzed in chunks, scale the whole recording once with `prep_audio(scale=True)` and
            then pass `scale=None` to this function, so that every chunk is analyzed at the same level.

    Returns
    =======
        df : pandas DataFrame
            measurements at `step` second intervals.

    Note
    ====
    The columns in the returned dataframe are:
        * sec - time at the midpoint of each frame
        * f0 - estimate of the fundamental frequency in Hz - from `phon.CPP()`
        * cpp - cepstral peak prominence (dB) - from `phon.CPP()`
        * amp - amplitude envelope (dB) in the low frequency band (80-800 Hz)
        * per - periodicity of the signal below 900 Hz (0-1)
        * probv - probability of voicing; 0 where **per** is not above 0.55
        * voiced - a boolean, true if probv > threshold
    """
    threshold = np.max([0.0,np.min([1.0,threshold])])  # limit range to 0-1
    df = vad_features(y, fs, f0_range=f0_range, step=step, scale=scale)
    z = VAD_COEFS['intercept'] + VAD_COEFS['amp'] * df['amp'] + VAD_COEFS['cpp'] * df['cpp']
    df['probv'] = np.where(df['per'] > MIN_PERIODICITY, 1 / (1 + np.exp(-z)), 0.0)
    df['voiced'] = df['probv'] > threshold
    return df
