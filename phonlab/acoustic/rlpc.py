import numpy as np
from librosa import util, lpc, frames_to_time
from scipy.signal import fftconvolve, lfilter
from scipy.linalg import inv
from pandas import DataFrame
from numba import jit

# prep_audio, choose_order
from ..utils.prep_audio_ import prep_audio
from ..acoustic.choose_order_ import choose_order
from ..utils.deprecation import renamed_kwargs
from ..utils.validate import positive_step, step_samples

@jit(nopython=True, cache=True)
def weighted_cov(x,weight,npoles):
    # weighted covariance matrix, down-weighting samples with high LPC error
    C1 = np.zeros((npoles+1,npoles+1))
    for i in range(1,npoles+1):
        for j in range(1,npoles+1):
            for n in range(npoles+1,len(x)):
                C1[i][j] += x[n-i] * x[n-j] * weight[n]
    return C1[1:npoles+1,1:npoles+1]

@jit(nopython=True, cache=True)
def weighted_cor(x,weight,npoles):
    # weighted correlation matrix, down-weighting samples with high LPC error
    c1 = np.zeros((npoles+1))
    for j in range(1,npoles+1):
        for n in range(npoles+1,len(x)):
            c1[j] += x[n] * x[n-j] * weight[n]
    return c1[1:npoles+1]
    
@renamed_kwargs(s='step', l='length', preemphasis='preemph')
@positive_step
def RLPC_formants(x, fs, tf = 6000, preemph = 0.94,order = -1, base = "BIC", step = 0.01, 
                 length = 0.03, numiter=1, verbose=False, scale=True, fix_polarity=True):
    """An implementation of Lee's (1988) method for Robust Linear Prediction Coding. The method computes the residual signal from a conventional LPC analysis and then uses it to down-weight samples that produce large prediction error. It is possible to iterate the residual reweighting process more than once, though not much improvement is gained after the first iteration.  Formant frequencies are found from the LPC coefficients using polynomial root solving.  A couple of functions called by `RLPC_formants()` are accelerated by the use of numba just in time (JIT) compilation into machine code.  Therefore, the first call to `RLPC_formants()` will be slower (by about 10 ms) than subsequent calls.

    Note that unlike other formant analysis functions, this one returns both a dataframe with analysis results and also a 2D matrix with time-varying LPC coefficients.
    
    Parameters
    ==========
    x : ndarray
        a 1D array of audio samples
    fs : int
        the sampling rate of samples in x. 
    tf : int (default = 6000)
        The top frequency of the analysis band.  The input signal will be resampled to a rate of tf*2.  
    preemph : float (default = 0.94)
        value of a high frequency preemphasis (spectral tilt) factor (0-1).
    order : int (default = -1)
        The LPC 'order' (i.e. the number of coefficients in the LPC filter.  A value of -1 uses the function phon.choose_order() to determine the best value for this parameter. 
    base : string (default = 'BIC')
        If `order` is -1, then use this base ('BIC' or 'coef') in phon.choose_order().
    step : float (default = 0.01)
        the interval (in seconds) between successive formant measurements.
    length : float (default = 0.03)
        duration (in seconds) of analysis frames.  The frames are not windowed: neither Burg's method, which provides the starting LPC coefficients, nor the weighted covariance method that refines them assumes that the signal is zero outside of the frame, so no window is needed to avoid edge effects.  (Tapering the signal would also interact with the robust sample weights, because it makes the residuals near the edges of a frame small.)
    numiter : integer (default = 1)
        Number of robust LPC iterations to perform.  If this value is 0 the results of the conventional LPC analysis are returned with no robust recalculation of the linear prediction.
    verbose : boolean (default = False)
        Print diagnostic messages
    scale : bool, float or None, default = True
        Passed to `prep_audio()`.  With `True` the audio is peak-normalized to -1 dBFS before analysis, so the result does not depend on the level of the input.  The `gain` column is proportional to the power of the audio, so it depends on the level.  **When a long recording is processed in chunks, scale the whole recording once with `prep_audio()` and pass `scale=None` for every chunk.**  This is required because the `gain` column depends on the level of the audio (the formants and bandwidths do not); with `scale=True` each chunk would be scaled to its own peak, so the values would differ from chunk to chunk.
    fix_polarity : bool, default = True
        Passed to `prep_audio()`.  With `True` a heuristic inverts the waveform if its largest peak is negative (so that positive pressure is a positive value).  The decision is made on the audio that is passed in, so different chunks of one recording can be treated differently.  When a long recording is analyzed in chunks, set the polarity of the whole recording once (`prep_audio(..., fix_polarity=True)`) and pass `fix_polarity=False` for each chunk.
            
    Returns
    =======
    df - a pandas dataframe with columns as described in the note below.
    A - a two-dimensional numpy matrix with the LPC coefficients for each analysis frame.

    Note
    ====
    The columns in the output dataframe are:
        * sec - midpoint time of the frame 
        * gain - the LPC gain (variance of the residual) for each frame.  The first `order` samples of the residual, which depend on the (unknown) samples before the start of the frame, are not included.
        * F1-4 - the lowest four vowel 'formants' - vocal tract resonances.
        * BW1-4 - bandwidths of the vowel formants

    Resonances with a bandwidth wider than 800 Hz are rejected: the formant and its bandwidth are NaN (NaN sorts to the end of the frame's formants).  If a frame has fewer than four resonances, the missing formants and bandwidths are NaN.

    References
    ==========
    
    C.H. Lee (1988) On robust prediction of speech. `IEEE Transactions on Acoustics, Speech and Signal Processing`, 36,5: 642-650.
    
    """
    target_fs = tf*2
    
    x, fs = prep_audio(x, fs, target_fs = target_fs, preemph = preemph,
                       scale = scale, verbose = verbose, fix_polarity = fix_polarity)
    
    frame_length = int(fs*length)
    hop = step_samples(step, fs)
       
    if order<0:  # guess the correct LPC order
        order,time = choose_order(x,fs,length, base='BIC', verbose=verbose)
        if verbose:
            print(f"in RLPC_formants(), order is {order}, taken at time {time:.3f}")
    
    frames = util.frame(x, frame_length=frame_length, 
                                hop_length=hop, axis=0) 
    t = frames_to_time(range(frames.shape[0]),sr=fs, 
                               hop_length=hop, n_fft=frame_length)
    resid = np.zeros_like(frames)

    A = lpc(frames, order=order)  # get conventional lpc coefficients
    nb = A.shape[0]  # the number of frames in the LPC analysis

    # begin robust LPC process
    for iter in range(numiter):  # iterate this loop numiter times
        for i in range(nb):
            resid[i] = lfilter(A[i], [1.0], frames[i]) # prediction error
        # The first `order` residuals depend on the (unknown) samples before the frame, since
        # lfilter() starts with zero initial conditions, so they are not used to estimate the scale
        sd = np.std(resid[:,order:],axis=1)
        temp = np.clip(resid/sd[:,None],a_min=-1.5,a_max=1.5)  # min/max clipping
        weight = (sd[:,None] * temp)/resid   # down weight samples with high error
        for i in range(nb):  # recompute A frame by frame
            C = weighted_cov(frames[i],weight[i],order)
            c = weighted_cor(frames[i],weight[i],order)
            A[i,1:order+1] = np.dot(-inv(C), c)

    # Now we have the refined LPC coefficients 
    if (order-2)/2 < 4: 
        nf = int((order-2)/2)  # the number of formants that will be computed
    else:
        nf = 4  # the number of formants that will be returned

    formants = np.empty((nb,nf))  # arrays to be filled by analysis
    bandwidths = np.empty((nb,nf))

    for i in range(nb):  # find formants from LPC coefficients (A) using root solving
        roots = np.roots(A[i,:])  # solve for the roots of the polynomial
        roots = roots[np.imag(roots)>0]  # only keep one of each conjugate pair; real roots are not resonances
        fr = np.angle(roots) *  fs/(2 * np.pi)  # calculate formant frequencies from them
        bw = -(fs/(np.pi)) * np.log(abs(roots)) # calculate bandwidths from them
        resid[i] = lfilter(A[i], [1.0], frames[i]) # prediction error
        
        # A wide bandwidth criterion (about 800 Hz) is needed to capture fast moving formants.
        wide = bw>800
        fr[wide] = np.nan  # reject formants with too wide bandwidth, NaN sorts to the end of the array
        bw[wide] = np.nan  # and don't report the bandwidth of a rejected formant
        srt = np.argsort(fr)  # get the sort order so you can apply it more than one array
        fr = fr[srt]  # sort the formants from lowest to highest
        bw = bw[srt]  # use the same sort order with the bandwidth array

        n = min(nf, len(fr))  # a frame with several real roots can have fewer than nf resonances
        formants[i,:] = np.nan
        bandwidths[i,:] = np.nan
        formants[i,:n] = fr[:n]
        bandwidths[i,:n] = bw[:n]

    # lfilter() starts each frame with zero initial conditions, so the first `order` residuals are
    # not prediction errors (the very first one is just the sample value).  They are left out of the
    # gain, otherwise a frame that happens to begin at a large sample value has an inflated gain.
    # The variance is divided by the number of samples that remain, which equals the frame length
    # minus the order -- the same divisor as before.
    gain = np.var(resid[:,order:],axis=1)
    list = ['sec',] + [f"F{i}" for i in range(1,nf+1)] + [f"BW{i}" for i in range(1,nf+1)] + ['gain']
    df = DataFrame(np.concatenate((t.reshape(nb,1), formants, 
                                   bandwidths, gain.reshape(nb,1)), axis=1),columns=(list))

    return df,A
