import numpy as np
from librosa import util, lpc
from scipy.signal import lfilter,windows,find_peaks
from ..acoustic.amp_env import amplitude_envelope

PENALTY = 2.5        # multiplies the usual BIC penalty, order*log(n)
ORDER_STEP = 2       # the orders tested are this far apart, and this is added to the best one
LEVEL_RANGE = 25     # frames are only taken where the envelope is within this many dB of its maximum
SEARCH_STRETCHES = 6 # in long audio, frames are looked for in this many stretches ...
STRETCH_DUR = 10     # ... of this many seconds each, spread evenly through the signal

def choose_order(x,fs,length=0.03, n_frames=10, robust=False, verbose=False):
    '''The most impactful parameter in LPC formant tracking is the 'order', the number of LPC coefficients to use in calculating a fit to the spectrum.  Many authors propose a rule of thumb having to do with the expected number of formants in the analyzed frequency range: namely that the order should be 2*nf + 2 (two times the number of formants expected in the frequency range of the analysis [0, fs/2] plus 2). 
    
This function instead tests a number of different values of LPC order (from fs/1000 - 2 to fs/1000 + 6, in steps of 2) using several frames of audio.  The procedure is to (1) find the peaks of the band-limited (120Hz to 3000Hz, or to 90% of the Nyquist frequency if that is lower) amplitude envelope of `x`, which are the loudest parts of the vowels, (2) take a 30 ms (by default) frame of audio waveform samples around each of the `n_frames` highest peaks, (3) calculate LPC coefficients and the Bayesian Information Criterion (BIC) of the LPC residual for each of the orders in each frame, with the BIC penalty for the number of coefficients multiplied by 2.5, (4) find the order that has the lowest BIC when the BICs of the frames are added up, and (5) return that order plus 2 (but not more than the highest order tested).  Steps 3 and 5 were chosen to give the most accurate formant tracks on the VTR corpus of hand-corrected formants, see `test/bench_choose_order.py`: an order that is too low loses formants, which costs more than an order that is a little too high.

A single frame gives a noisy estimate (it may be a vowel that is not typical of the speaker), so the frames are chosen to sample several different vowels: peaks of the envelope must be at least 0.1 seconds apart.  Frames are only taken where the envelope is within 25 dB of its maximum, so that silence and faint noise are not used.  Loud noise is not detected.

If the audio has fewer than `n_frames` separate peaks (for example, a recording of one vowel), the remaining frames are taken at the highest parts of the envelope that are not already covered, with the frames overlapping by up to half of their length.  If even this gives fewer than `n_frames` frames, all of the frames that fit are used.  With `n_frames=1` only the frame at the highest peak is used.

So that the function is fast with long recordings, when `x` is longer than 60 seconds the frames are looked for only in six 10 second stretches spread evenly from the start to the end of the signal.

The choice does not depend on the level of the audio, because a change in level adds the same amount to the BIC of every order.  The first `order` samples of a frame's residual are not used, because they depend on samples before the start of the frame.

The frequency band and the range of orders that are tested assume speech.  For other kinds of audio, it will be better to choose the order directly.

Parameters
----------
    x : ndarray
        a one-dimensional numpy array with audio waveform samples 
    fs : int
        the sampling frequency of *x*
    length : float (default=0.03)
        the duration (in seconds) of the analysis frame (default=0.03)
    n_frames : int (default=10)
        the largest number of frames of audio, at different peaks of the amplitude envelope, whose BICs are added.
    robust : boolean (default = False)
        if True, down-weight the samples of the residual that are large compared to the rest (more than 1.5 standard deviations from zero), using the weights of `RLPC_formants()`, when the variance of the residual is calculated.  The large samples in the residual of voiced speech are the glottal pulses, so this makes the variance a measure of how well the LPC filter fits the residual during the closed phase of the glottal cycle, when the vocal tract resonances are least affected by the excitation.
    verbose : boolean (default = False)
        if True, print messages about the operation of the function
        
Returns
-------
    lpc_order : int
        the chosen `order` term for LPC analysis
    '''
    # ---- 1. bandpass from 120 to 3000 (the upper edge must be below the Nyquist frequency,
    #         so it is lowered when fs <= 6000)
    bounds = [120, 3000]
    if bounds[1] >= fs/2:
        bounds[1] = 0.9 * fs/2
    n_frames = max(int(n_frames), 1)
    frame_length = int(fs*length)
    half_frame = frame_length//2
    # ----- 2. find the centers of the frames: the highest peaks in the bandpassed signal, at least 0.1 sec apart
    # in long signals look only in some stretches of the signal, spread from the start to the end
    stretch = int(STRETCH_DUR*fs)
    if len(x) > SEARCH_STRETCHES*stretch:
        starts = np.linspace(0, len(x)-stretch, SEARCH_STRETCHES).astype(int)
    else:
        starts, stretch = [0], len(x)
    peak_gap = max(int(0.1*fs), 1)
    hop = max(half_frame, 1)
    # candidate frame centers (sample numbers in x) and the envelope there: the peaks, and a grid of points
    peak_at, peak_env, grid_at, grid_env = [], [], [], []
    for s in starts:
        # only the locations and relative heights of the peaks are used
        env, _ = amplitude_envelope(x[s:s+stretch],fs,target_fs=fs,bounds=bounds,scale=None)
        peaks, _ = find_peaks(env, distance=peak_gap)
        if len(peaks) == 0 or env[peaks].max() < env.max():
            peaks = np.append(peaks, np.argmax(env))   # (find_peaks() does not find a peak at the very start or end)
        peak_at.append(peaks + s)
        peak_env.append(env[peaks])
        grid = np.arange(0, len(env), hop)
        grid_at.append(grid + s)
        grid_env.append(env[grid])
    peak_at, peak_env = np.concatenate(peak_at), np.concatenate(peak_env)
    grid_at, grid_env = np.concatenate(grid_at), np.concatenate(grid_env)
    threshold = peak_env.max() * 10**(-LEVEL_RANGE/20)

    centers = []
    def add_frames(at, env, gap):
        for j in np.argsort(-env, kind='stable'):
            if len(centers) >= n_frames or env[j] < threshold: break
            if all(abs(at[j]-c) >= gap for c in centers):
                centers.append(int(at[j]))
    add_frames(peak_at, peak_env, peak_gap)
    # if there are not enough separate peaks, fill in with the highest parts of the signal that are
    # not already covered (frames overlapping by at most half)
    add_frames(grid_at, grid_env, hop)
    # ---- 3. find the best LPC order for the frames
    os = (fs//1000) - 2  # starting possible order
    if os<=6: os = 8
    oe = (fs//1000) + 7  # ending possible order
    orders = list(range(os,oe,ORDER_STEP))
    BIC = np.zeros(len(orders))
    for i in centers:
        start = i-half_frame
        if start < 0 or i+half_frame > len(x):
            # the peak is too close to the start or end of x for a frame centered on it,
            # so shift the frame to lie inside x
            start = min(max(start, 0), max(len(x) - 2*half_frame, 0))
        myframe = x[start:start+2*half_frame]
        for k,o in enumerate(orders):
            A = lpc(myframe, order=o)  # Calculate lpc coefficients
            resid = lfilter(A,[1.0],myframe)[o:] # get residual signal (without the samples that depend on what came before the frame)
            if robust:
                sd = np.std(resid)
                w = np.minimum(1.0, 1.5*sd/np.maximum(np.abs(resid), np.finfo(float).tiny)) if sd > 0 else np.ones(len(resid))
            else:
                w = np.ones(len(resid))
            sigma2 = np.sum(w*resid**2)/max(np.sum(w), np.finfo(float).tiny) #  error variance 
            n = max(np.sum(w), 2.0)   # the number of residual samples (weighted)
            BIC[k] += (n*np.log(max(sigma2, np.finfo(float).tiny))) + (PENALTY * o * np.log(n))   # (a silent frame has no error variance)
    best = int(np.argmin(BIC))
    order = orders[min(best+1, len(orders)-1)]   # one step (ORDER_STEP) above the best
    if verbose:
        for o,b in zip(orders,BIC):
            print(f"{o}: BIC = {b:.1f}")
        print(f"lowest BIC at order {orders[best]}, so order={order}, from {len(centers)} frames")
    return order
