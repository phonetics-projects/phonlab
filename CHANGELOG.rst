Changelog
=========

All notable changes to phonlab are listed here, newest first.  Each release has a
**Breaking changes** section first, which lists changes that can alter your results or
make existing code fail.  Read it before upgrading.

Version numbers
---------------

phonlab is still in beta (version 0.x), and versions are numbered ``0.MINOR.PATCH``.

* A **MINOR** release (0.1.0 to 0.2.0) may contain breaking changes: changes to function
  parameters or defaults, to the columns or units of what a function returns, or to
  the numerical values it computes.
* A **PATCH** release (0.1.0 to 0.1.1) contains bug fixes and backward-compatible additions
  only.  Fixes that change numerical results are listed in the notes.

When practical, a change that would break existing code is announced with a warning for
at least one MINOR release before it takes effect.

To avoid surprises, pin the version you have tested your analysis with, for example in a
``requirements.txt`` file::

    phonlab>=0.1,<0.2

Older releases stay available on PyPI (``pip install phonlab==0.0.70``) and their
documentation stays on Read the Docs, e.g. https://phonlab.readthedocs.io/en/v0.0.70/ .
The docs for the newest release are at https://phonlab.readthedocs.io/en/stable/ .


Unreleased
----------

Breaking changes
~~~~~~~~~~~~~~~~

* **The talker parameters are chosen from a sample of speech near the middle of the audio**: frames where the
  ``probv`` of ``VAD()`` is above 0.9.  ``choose_order()`` and ``choose_speaker()`` take 5 s of speech from the
  middle 20 s; ``get_medianF0()`` takes 10 s from the middle 40 s, and ``get_f0_range()`` 20 s from the middle
  80 s.  More audio is used when that holds too little speech.  This can change the values chosen for long recordings.
* ``IFC_formants(speaker=-1)`` chooses the preset from the whole of **x** (from its middle), not the first 15 s.
* ``get_f0_range()`` now returns ``[60, 1.75 * q75]``, where q75 is the 75th percentile of f0 (the factor was
  1.5), with f0 measured by ``get_f0_shs()``.
* ``get_f0_range()`` fits a range only to 10 s or more of speech (new ``min_speech`` parameter).  With less it
  returns [60, 400] and warns, so ``CPP()`` and ``get_f0_shs()`` on short files use [60, 400] unless you pass
  ``f0_range``.
* ``get_medianF0()`` has ``threshold=0.9`` (0.8), which also affects the ``f0median`` that ``gci()`` and
  ``TVLP_formants()`` estimate.

Added
~~~~~

* ``RLPC_formants()``, and so ``sgram()`` and ``typed_sgram()`` with ``type='lpc'``, warn when the top
  frequency is above 8000 Hz (audio sampled above 16000 Hz in ``typed_sgram()``).  At those rates the analysis
  can raise ``ValueError: array must not contain infs or NaNs``, so downsample the audio first.

Fixed
~~~~~

* ``interpolate_measures()`` could raise ``ValueError`` for a time exactly halfway between two measurements,
  because rounding put it just past the default tolerance.

0.3.1 (2026-12-30)
------------------

Breaking changes
~~~~~~~~~~~~~~~~

* **Python 3.11 or later is required** (it was 3.10).
* **The minimum versions of some packages are higher:** numpy 2.4, scipy 1.16, librosa 0.11, pandas 3.0 and
  numba 0.67.  Installing this release upgrades older copies of them.  pandas 3.0 changes some pandas
  behavior that your own code may depend on.

Fixed
~~~~~

* ``get_medianF0()`` raised ``NameError`` in 0.3.0 when it had to measure f0 itself, as did ``gci()`` and
  ``TVLP_formants()`` when no median f0 was given.

0.3.0 (2026-12-30)
------------------

Breaking changes
~~~~~~~~~~~~~~~~

* **CPP() chooses f0_range to suit the talker by default** (it was [60,400]), with ``get_f0_range()``.  In
  recordings with 2 s or more of voiced speech, ``f0`` changes, and ``cpp`` changes a little in the frames where
  the cepstral peak found is a different one.  With less voiced speech the range is [60,400] as before, with a
  warning.  Pass ``f0_range=[60,400]`` for the old results.  When processing a long recording in chunks, or many
  files of one talker, call ``get_f0_range()`` once and pass the result.  ``VAD()`` passes its own range to
  ``CPP()``, so its results do not change.
* **The cepstrum of CPP() and compute_cepstrogram() is now computed from the whole, mirrored, log spectrum.**
  It was computed from the non-negative frequencies padded with zeros, which put ripple under the cepstral peak.
  **CPP() also uses a 60 ms window by default** (it was 40 ms).  ``cpp`` values are not comparable with those of
  earlier versions: on two corpora the mean in voiced frames rose by about 3.5 dB, and the correlation with the
  old values, frame by frame, was 0.80.  f0 is much better (RMSE against reference f0 fell from 35 to 28 Hz and
  from 50 to 30 Hz, with the automatic ``f0_range``).
* **VAD() has new coefficients** to go with the new ``cpp``.  At the default ``threshold`` it finds more voiced
  frames (80% to 84% on the FDA database), with slightly more unvoiced frames called voiced (0.8% to 1.1%), so
  ``probv`` and ``voiced`` change, and with them the results of functions that use ``VAD()``.
* **egg_to_oq() measures peak_height from zero, and its default is 0.14.**  The differentiated EGG is now
  divided by its local maximum, where it was range-normalized, so ``peak_height`` is a proportion of the largest
  closing peak and a value chosen for the old scale (the default was 0.5) does not carry over.  Closing instants,
  OQ, f0, ``voiced`` and the ``degg_max`` diagnostic change.  Against reference closing instants of two talkers
  (FDA evaluation database), one setting now suits both: 3% and 11% are missed, with 1% and 2% false.
* **get_f0_shs() now uses Sun's (2002) SHR method**, so ``f0``, ``shr`` and ``rms`` all change.  By default
  ``f0_range`` is now chosen with ``get_f0_range()`` (it was [50,400]), and the window is 60 ms when the top of the
  range is below 250 Hz and 40 ms otherwise (it was always 60 ms).  The default ``shr_threshold`` is 0.2
  (it was 0.3, on a different scale).  Against EGG reference f0, with ``f0_range=[60,400]``, RMSE fell from 42 to
  19 Hz on one corpus and from 52 to 22 Hz on another; the threshold was chosen on these two corpora.  ``shr`` is
  now 0 (it was NaN) when no subharmonic is measured, and f0 is NaN in the few frames with no spectral peak.
  ``rms`` is measured over the whole spectrum.  The function is also about 4 times faster and no longer uses
  memory in proportion to the square of the recording's length.
* **get_f0_acd() needs only two spectral peaks to give an f0 value** (it was three), so fewer frames are NaN,
  mostly in high pitched voices.  On a female talker with EGG, frames with a value went from 77% to 95% of voiced
  frames, with no loss of accuracy.
* **gci() estimates f0median when it is not given.**  The default was 170 Hz; it is now measured with ``get_medianF0()``,
  the median ``get_f0()`` value in the voiced frames found by ``VAD()`` (170 Hz if there is less than 0.2 s of voicing), so results change for calls without
  ``f0median``.  Against EGG recordings of 10 speakers, leaving it at 170 Hz missed about 1 cycle in 10; with a
  measured value about 1 in 100.  The value used is in ``df.attrs['f0median']``.  Pass it for every chunk when a
  recording is analyzed in chunks.
* **TVLP_formants() estimates f0median when it is not given**, as ``gci()`` does, where the default was 200 Hz.
  The value is also the default ``min_freq``, so results change for calls without ``f0median``.  On the VTR
  database the mean relative error of F1-F3 in vowels went from 9.5% to 9.2%.  The value used is in
  ``df.attrs['f0median']``; pass it for every chunk when a recording is analyzed in chunks.  Both functions have
  a new ``f0_range`` argument for the estimate.
* **The polarity heuristic of prep_audio() is new** (``fix_polarity=True``).  The audio is inverted if the skewness
  of its first difference is below -0.1; it was inverted if its largest peak was negative.  On 320 recordings of 10
  speakers with the right polarity the old rule inverted 34 and the new one 1 (at 16000 Hz).  Functions that set the polarity
  through ``prep_audio()`` are affected.
* **gci() finds instants more accurately.**  Its ``fix_polarity`` argument now applies to all of the analysis: it
  used to invert the LPC residual only, not the mean based signal.  The LPC residual is now computed in 25 ms
  frames (they were 40 ms).  Against EGG recordings of 10 speakers, the share of cycles with an instant within
  0.25 ms of the EGG rose from 71% to 76%.  ``TVLP_formants()`` uses ``gci()``, so its results change too.
* **TVLP_formants() analyzes audio up to 4000 Hz by default** (``tf=4000``, it was 6000), with ``order=8`` (it was
  chosen by ``choose_order()``), ``preemph=0.97`` (0.95) and no limit on formant bandwidth (800 Hz), as Gowda et
  al. (2020) did.  The error of F1-F3 is smaller, with about the
  same share of frames detected, and it is about twice as fast, but F4 is often missing; pass
  ``tf=6000, order=None, preemph=0.95, max_bandwidth=800`` for the old settings.
* **gci() no longer reports each glottal closure instant one sample early.**  The times in ``sec`` are one sample
  (of ``target_fs``) later, so results of functions that use ``gci()`` can change slightly.
* **TVLP_formants() uses the QCP weighting of Gowda et al. (2020).**  The duration quotient is 0.8 (it was 0.7)
  and the ramp is 0.375 ms (4 samples at the default ``tf``, as before), so results change with ``qcp=True``.

* **TVLP_formants() no longer returns rows past the end of the audio.**  Those rows described the padding of the
  last analysis frame.
* **VAD() measures audio resampled to 8 kHz**, resampling and scaling it once for all of its measurements.  The
  coefficients were retrained with ``examples/train_vad.py``.  ``cpp`` values are about 2 dB lower than before,
  and ``f0`` differs a little.
* **VAD() no longer calls noise voiced.**  A frame must now be periodic as well as loud: there is a new ``per``
  column, and ``probv`` is 0 where ``per`` is not above 0.55.  White noise on its own went from 66% of frames
  voiced to 1%, pink noise from 95% to 8%.  Some voicing in speech is lost too: on EGG recordings the share of
  voiced frames found went from 85% to 83%.  This changes the results of ``prep_audio()`` (``peak='voiced'``),
  ``gci()`` and ``TVLP_formants()`` for some audio.
* **DPPT_formants() gives different formants.**  The search in every frame now starts from the same analysis
  radius (1.10) and only lowers it; it started from the average radius of the earlier frames.  Against the hand-corrected VTR
  formant tracks the mean error of F1-F3 in vowels falls from 15.7% to 13.2% (training files) and from 16.6% to
  14.1% (test files), but most frames change.  A frame no longer depends on the frames before it, so audio that
  is analyzed in chunks gives the same results as the whole recording.  It is about 10% slower.
* **prep_audio() scales by the peak in voiced speech by default** (``peak="voiced"``; it was the largest sample).
  Every function that scales its audio with ``prep_audio()`` is affected.  Results change where the loudest sample
  is not in voiced speech, for example a click or a burst of noise.  If no voiced peak is found (no voicing, or
  less than 0.3 s of audio) the largest sample is used, as before (with a warning if ``verbose=True``).  Pass
  ``peak="absolute"`` to ``prep_audio()`` for the old scaling.
* **The old names of renamed parameters no longer work.**  ``s``, ``l``, ``w``, ``hop_dur``, ``step_sec``,
  ``step_size``, ``frame_duration_sec``, ``pre`` and ``preemphasis`` were accepted by keyword with a
  ``DeprecationWarning``.  Use ``step``, ``length`` and ``preemph``.  ``Audspec.step_size`` is also removed:
  use ``Audspec.step``.
* **choose_order() chooses the LPC order in a new way, and has no ``base`` argument.**
  **It now returns only the order**, not ``(order, time)``: use ``order = choose_order(x, fs)``.  It adds up the BIC of up to
  10 frames (the ``n_frames`` argument) at the highest peaks of the amplitude envelope, at least 0.1 s apart, so that
  several vowels are sampled and not just the loudest one.  The penalty for the number of coefficients is 2.5 times
  the usual BIC penalty, and the order returned is 2 more than the one with the lowest sum (but not more than the
  highest order tested).  Frames are only taken within 25 dB of the maximum of the envelope; a short recording that
  has fewer separate peaks gets its extra frames from the highest parts of the envelope, overlapping by up to half a
  frame.  In audio longer than 60 s the frames are looked for in six 10 s stretches spread through the signal, so
  the time it takes does not grow with the length of the recording.  The first ``order`` samples of each residual,
  which depend on samples before the frame, are no longer used.  Results change for every function that chooses the
  order itself (``order=-1``): ``LPC_formants()``, ``RLPC_formants()``, ``TVLP_formants()``, ``nasality()`` and
  ``track_formants()``.  The ``base='coef'`` method (the first LPC coefficient) was removed, and so was the ``base``
  argument of ``RLPC_formants()``; the parameters after it moved up one place.  The new ``robust=True`` argument
  down-weights the large samples of the residual (the glottal pulses) when the BIC is calculated.
* **``amplitude_envelope()`` keeps the sampling rate of its input by default** (``target_fs=None``); it was
  22050 Hz.  Pass ``target_fs=22050`` for the old output.
* **``DPPT_formants()`` and ``h2h1()`` no longer take some of the arguments added during this development
  cycle** (``scale`` and ``fix_polarity`` for ``DPPT_formants()``, ``scale`` for ``h2h1()``).  ``burst()`` does
  not rescale the audio it is given.

Deprecated
~~~~~~~~~~

* **track_formants() is deprecated and will be removed in 0.4.0.**  It gives a ``FutureWarning``.  Use
  ``LPC_formants()``, ``IFC_formants()`` or ``RLPC_formants()`` instead.  ``track_formants(x, fs)`` is
  ``LPC_formants(x, fs, preemph=1.0)``, and ``track_formants(x, fs, method='ifc')`` is
  ``IFC_formants(x, fs, preemph=1.0)``.  The new functions do not return the ``rms``, ``f0`` and ``c``
  columns: use ``get_rms()`` and ``get_f0()``.
* **gci_sedreams() now gives a** ``FutureWarning`` **instead of a** ``DeprecationWarning`` **(which Python hides
  unless the code that calls it is in the main script).**  Use ``gci()``.

New
~~~

* **A Pitch Tracking vignette** compares the f0 functions with laryngograph measurements on two databases.
* **A Formant Tracking vignette** compares the formant tracking functions with the hand-corrected formant frequencies in the VTR database.
* **A vignette about processing long files in chunks** provides guidelines for breaking a long file into chunks for real time applications.
* **get_f0_range()** chooses ``f0_range`` from a talker's speech: [60, 1.5*q75], where q75 is the 75th
  percentile of f0 in voiced frames.  ``get_f0()``, ``get_f0_srh()``, ``get_f0_acd()``, ``get_f0_shs()``, ``CPP()`` and
  ``HNR()`` call it when ``f0_range=None``, and record the range used in ``df.attrs['f0_range']``.
* ``add_voicing_info()`` adds the columns of ``VAD()`` to a time series dataframe, such as formant or f0
  measurements.  Values measured in voiceless frames can be replaced with NaN (``voiced_only``).
* ``get_medianF0()`` returns the median f0 of the voiced frames, measured with ``get_f0_shs()`` or taken from a
  dataframe with an ``f0`` column.
* ``choose_speaker()`` picks the ``speaker`` preset of ``IFC_formants()`` (0 or 1) from the talker's deltaF,
  measured with ``RLPC_formants()``, and returns both.  ``IFC_formants(x, fs, speaker=-1)`` calls it on the first 15 seconds of
  the audio.  The default ``speaker=0`` is unchanged.
* **A ``scale`` parameter for functions that call ``prep_audio()``.**  The default, ``scale=True``, is the
  same as before (the audio is peak-normalized to -1 dBFS before analysis, so results do not depend on the
  level of the input).  Pass ``scale=None`` to analyze the audio at the level it already has.  This is for
  processing a long recording in chunks: scale the whole recording once with ``prep_audio()``, then pass
  ``scale=None`` for every chunk, so that level-dependent measurements (the ``rms`` column of ``get_f0()`` and
  the other f0 trackers, ``CPP()``, ``VAD()``, ``HNR()``, ``mfcc()`` ``c0``, ``sgram()`` dB levels, and so on)
  do not change from chunk to chunk.  The parameter is on ``get_f0()``, ``get_f0_srh()``, ``get_f0_shs()``,
  ``get_f0_acd()``, ``HNR()``, ``CPP()``, ``cepstral_smooth()``, ``VAD()``, ``amplitude_envelope()``,
  ``LPC_formants()``, ``RLPC_formants()``, ``TVLP_formants()``, ``DPPT_formants()``,
  ``track_formants()``, ``nasality()``, ``nasalance()``, ``h2h1()``, ``burst()``, ``lpcresidual()``, ``gci()``,
  ``sgram()``, ``Audspec.make_zgram()``, ``mfcc()``, ``vocode()`` and ``sine_synth()``.  It is passed on to every
  inner call of ``prep_audio()``, ``amplitude_envelope()``, ``VAD()`` and ``lpcresidual()``.  (In ``sgram()`` a string
  ``scale`` still goes to ``compute_mt_sgram()`` for ``type='multitaper'``.)  Some results still depend on the
  chunk for other reasons: the LPC order chosen by ``choose_order()`` when ``order=-1`` (pass ``order``), and
  the adaptive f0 range of ``get_f0_srh()``.
* **A ``fix_polarity`` parameter** (default ``True``, as before) on ``lpcresidual()``, ``gci()``,
  ``RLPC_formants()``, ``DPPT_formants()``, ``HNR()`` and ``TVLP_formants()``, and on ``get_f0_srh()`` and
  ``nasality()``, which pass it on.  The polarity heuristic decides from the audio it is given, so different
  chunks of one recording can be inverted differently.  To analyze in chunks, set the polarity of the whole
  recording once with ``prep_audio(..., fix_polarity=True)`` and pass ``fix_polarity=False`` for the chunks.
  With ``scale=None``, ``fix_polarity=False`` and ``normalize=False``, ``lpcresidual()`` of chunks is identical
  to ``lpcresidual()`` of the whole recording, and ``gci()`` finds the same instants.
* **A ``normalize`` parameter on** ``gci()`` (default ``True``, as before), passed to ``lpcresidual()``.  With
  ``normalize=False`` the residual keeps its level, so ``soe`` is in the units of the (scaled) audio and
  ``cthresh`` is in those units too, instead of being relative to the largest peak in the audio that was passed in.
  With ``scale=None``, ``fix_polarity=False`` and ``normalize=False``, ``soe`` for chunks of a recording matches
  ``soe`` for the whole recording.  ``gci()`` also now chooses the residual peaks that set its estimate of
  where the instants fall within each cycle relative to the largest peak (30%), which is what the default
  ``normalize=True`` did before, so the results with the defaults are unchanged.
* **A ``ratioGCI`` parameter on** ``gci()``: where each glottal closure instant is expected to fall in its cycle of
  the mean based signal (0 to 1).  By default it is estimated from the audio, as before, and the value that was
  used is now given in ``df.attrs['ratioGCI']``.  When a recording is analyzed in chunks, estimate it once and
  pass it for every chunk, so that the chunks find the same instants as the whole recording (without it,
  chunks shorter than about 30 s can shift some instants by a few samples).
* **A ``peak`` parameter on** ``prep_audio()``: ``peak="absolute"`` scales by the largest
  sample, and ``peak="voiced"`` (the default, see Breaking changes) scales by the largest sample that occurs in voiced speech, so that a click, a pop
  or a short burst of noise does not set the level of the whole recording.  The loudest peaks are tried in order,
  and each is accepted if ``VAD()`` finds at least 40 ms of sustained voicing around it.  The artifact is then
  left above the target level (and above full scale, which ``outtype="int"`` clips).  If no voiced peak is
  found the absolute peak is used, and with ``verbose=True`` a warning is issued.  Sustained noise that ``VAD()`` scores as voiced is
  not rejected.  Use it once on the whole recording before it is cut into chunks.

Fixed
~~~~~

* **HNR() is about 4 to 5 times faster**, with identical results.
* **get_f0_acd() is about 2.5 times faster**, with identical results.
* **get_f0_srh() looked for harmonics at half of the intended frequencies**, so it could report twice the f0,
  especially in low pitched voices.  On a male talker with EGG, the share of voiced frames with an f0 more than 20%
  off went from 95% to 5%.  All ``f0`` and ``srh`` values of the function change.
* **TVLP_formants() no longer reports a formant at the Nyquist frequency.**  A real root of the LPC polynomial
  is not a resonance, but it could appear as a formant just below ``tf`` Hz (on some computers and not others).
  Such values are now NaN, as in ``LPC_formants()`` and ``RLPC_formants()``.


0.2.0 (2026-11-09)
------------------

Breaking changes
~~~~~~~~~~~~~~~~

* **gci_sedreams() is now gci().**  The new name is shorter.  ``gci()`` is based on the ``sedreams``
  function of COVAREP, as before, and the documentation now says so.  The old name still works, with a
  ``DeprecationWarning``.
* **TVLP_formants() makes sure that a frame holds two glottal pulses.**  With ``qcp=True`` (the default) a
  ``length`` shorter than two periods of ``f0median`` (``2/f0median`` seconds) now gives a warning, and
  ``length`` is set to ``2/f0median``.  Nothing changes with the default ``length=0.1``.
* **A ``step`` of zero or less is now an error in every function that has one.**  ``step``
  (formerly ``s``) must be a positive number of seconds, and a ``ValueError`` is raised for
  zero, a negative number, NaN or a value that is not a number.  Before, ``sgram()`` quietly
  replaced ``s=0`` by the default, ``compute_mt_sgram()``, ``CPP()`` (with smoothing),
  ``Audspec()``, ``lpcresidual()`` and ``tandem_fric()`` accepted it, and the other functions
  failed with an obscure error from ``librosa`` or ``scipy``.
* **lpcresidual() scales each frame of the residual to the energy of the audio frame.**  It had a line
  for this, but the energy sums were over all the frames at once, which gave one number for the whole
  file that the final peak normalization then removed, so it did nothing, and the residual was the plain
  prediction error.  Now (``gain='speech'``, the default) each frame is scaled as in COVAREP's
  ``lpcresidual.m``, so the level of the residual follows the level of the speech.  The residual
  changes (correlation 0.8 with the old one), and so do the functions that use it:
  ``gci()`` (the times of the glottal closures hardly change, but ``soe`` and ``shimmer`` do),
  ``get_f0_srh()`` (the f0 of most frames is the same, a few frames change) and the ``h2h1()`` of a
  residual made by ``lpcresidual()``.  ``lpcresidual(y, fs, gain=None)`` and
  ``gci(x, fs, gain=None)`` give the old behavior.  ``TVLP_formants()`` uses ``gain=None`` for the glottal
  closure instants of its pitch-synchronous analysis, so its results do not change.
* **cepstral_smooth(): the quefrency axis is in ms and the frequency axis of the smoothed spectrum is
  corrected.**  ``quef`` was in seconds, although the documentation (and ``compute_cepstrogram()``) say
  ms, so it is now 1000 times larger.  ``freqE`` was shifted up by one bin: the smoothed spectrum was
  evaluated at ``k*fs/(2*nbins-1)`` but labeled ``(k+1)*fs/(2*nbins)``, an error of up to 1 Hz.  The axis now starts at 0 Hz.
  The values of the spectra are unchanged.  (``sgram(type='cepstral')`` uses this axis.)
* **sgram(type='mel') and sgram(type='bark') use ``step``.**  Before, ``s`` was ignored
  for ``type='mel'`` (it needed ``step_sec``), and ``s`` was raised to at least 5 ms for
  ``type='bark'``.  Now ``step`` sets the step for every type, and the default step of
  each type is unchanged.

Deprecated
~~~~~~~~~~

* **The step between analysis frames is always called** ``step`` **and the length of an
  analysis frame is always called** ``length``, **both in seconds.**  The functions had
  used ``s``, ``step_sec``, ``step_size`` and ``hop_dur`` for the step, and ``l``, ``w``
  and ``frame_duration_sec`` for the length.  The old names still work by keyword, but
  give a ``DeprecationWarning``, and were removed in 0.3.0.  Positional
  calls are not affected, because the order of the parameters did not change.  The
  results are the same.

  - ``step`` (formerly ``s``): ``CPP()``, ``DPPT_formants()``, ``HNR()``,
    ``LPC_formants()``, ``RLPC_formants()``, ``VAD()``, ``cepstral_smooth()``,
    ``compute_cepstrogram()``, ``compute_mt_sgram()``, ``compute_sgram()``, ``get_f0()``,
    ``get_f0_acd()``, ``get_f0_shs()``, ``get_f0_srh()``, ``get_rms()`` and
    ``lpcresidual()``.
  - ``step`` (formerly ``step_sec``): ``compute_mel_sgram()``.  ``step`` (formerly
    ``step_size``): ``Audspec()``, whose attribute is now ``Audspec.step``.  ``step``
    (formerly ``hop_dur``): ``egg_to_oq()``.
  - ``length`` (formerly ``l``): ``CPP()``, ``DPPT_formants()``, ``HNR()``,
    ``LPC_formants()``, ``RLPC_formants()``, ``cepstral_smooth()``, ``choose_order()``,
    ``compute_cepstrogram()``, ``get_f0_acd()``, ``get_f0_shs()``, ``get_f0_srh()``,
    ``get_rms()`` and ``lpcresidual()``.
  - ``length`` (formerly ``w``): ``compute_mt_sgram()``, ``compute_sgram()``,
    ``fricative()`` and ``tandem_fric()``.  ``length`` (formerly ``frame_duration_sec``):
    ``TVLP_formants()``.
  - **The pre-emphasis factor is always called** ``preemph``.  The functions had used ``pre``,
    ``preemph`` and ``preemphasis``.  ``preemph`` (formerly ``pre``): ``prep_audio()``,
    ``DPPT_formants()`` and ``TVLP_formants()``.  ``preemph`` (formerly ``preemphasis``):
    ``IFC_formants()``, ``LPC_formants()``, ``RLPC_formants()``, ``cepstral_smooth()``,
    ``nasality()`` and ``track_formants()``.  ``sgram()`` and ``Audspec.make_zgram()`` already used
    ``preemph``.  The old names still work by keyword with a ``DeprecationWarning``, and positional
    calls are not affected.
  - ``sgram()`` accepts ``step`` and ``length`` for every type of spectrogram.  The old
    names ``s``, ``step_sec``, ``step_size``, ``w`` and ``l`` still work.
  - ``smooth1d()`` and ``smoothn()`` keep their ``s``, which is the amount of smoothing and
    not a step.

Fixed
~~~~~

* ``compute_mel_sgram()`` now has the step and window that it documents at every sampling rate.
  At rates where 64 ms is not a power of two number of samples (22050, 44100 and 48000 Hz, but
  not 16000 or 32000) it used a window of the next power of two and a step that was too long (39 ms
  for a requested 10 ms at 44100 Hz).  Results at 16000 Hz are unchanged, and ``sgram(type='mel')``
  was not affected because it resamples to 16000 Hz.
* **The step between frames is the same number of samples in every function.**  The functions
  truncated ``step*fs`` to a whole number of samples (``int(0.29*100)`` is 28), and ``compute_sgram()``
  truncated a difference of times, which gave a step one sample too long in about a quarter of the
  combinations of sampling rate, ``length`` and ``step`` that I tried (for example ``length=0.03``,
  ``step=0.01`` at 16000 Hz).  All of them now use the nearest whole number of samples.  Results change
  by one sample in the frame spacing only where ``step*fs`` is not already a whole number.  A step
  shorter than half a sample is now an error.  ``nasality()`` failed with "analysis frames do not
  line up" at some steps, such as ``step=0.01`` at 12000 Hz.  ``egg_to_oq()`` now gives frame times
  from the hop in samples.
* **phonlab no longer changes numpy's error handling.**  Importing ``get_f0()`` (which happens when you first use any
  of the ``get_f0`` functions) called ``np.seterr(divide="ignore")``, which silenced divide-by-zero warnings in
  all of your code after that.  The values that phonlab computes do not change.  With speech the functions do not give
  any floating point warnings without it.  The places where silence gave one (``choose_order()``, ``egg_to_oq()``
  and ``rhythmogram()``) now handle it themselves, and ``get_f0_srh()`` of a pure tone, which
  failed with ``cannot convert float NaN to integer``, works.
* Docstrings that had not been updated: ``LPC_formants()`` (``l`` and a ``quiet`` parameter), ``tandem_fric()`` and
  ``compute_mt_sgram()`` (``w``), ``TVLP_formants()`` (the defaults of ``nformants`` and ``use_parallel``), ``CPP()`` (a
  ``return_Sxx`` parameter that does not exist, the default ``f0_range``, and the step of 0.002 s that is
  used when ``smooth`` is not 0), ``egg_to_oq()`` (``f0_range``), ``get_f0_srh()`` (the band of ``rms``),
  ``DPPT_formants()`` and ``cepstral_smooth()``.
* ``h2h1()`` gave wrong values unless the residual was sampled at 16000 Hz.  It resampled the
  residual to 16000 Hz but then filtered the original array, with a filter designed for 16000 Hz, so
  the narrow-band filter was centered on the wrong frequency (the h2h1 values were off by about 17 dB on
  average at 22050 and 44100 Hz).  ``lpcresidual()`` returns 16000 Hz audio by default, so
  results of the usual ``lpcresidual()`` then ``h2h1()`` sequence are unchanged.
* ``h2h1()`` no longer assumes that ``f0df`` is a complete, evenly spaced f0 analysis with the default index.
  It took the window length from ``f0df['sec'][0]`` and the step from ``f0df['sec'][1] - f0df['sec'][0]``
  rounded to the ms, so a dataframe that had been filtered (for example to the voiced frames), had another
  index, or had a step such as 7.5 ms gave a ``KeyError`` or measurements in the wrong windows.  It now makes
  one measurement in a window centered on the ``sec`` of each row.  It has a new parameter ``length``
  (the window length, by default twice the first ``sec`` as before) for dataframes that do not start at
  the first frame.  A row with no spectral peak is NaN.  The window now has exactly the length of the f0
  analysis window and is centered on its time.  Before, the length was rounded to the ms (47 ms for a
  window of 47.4 ms) and the window was centered a few samples early, so values for the ordinary
  output of an f0 function change slightly (typically by about 0.25 dB, but by more in the few frames
  where the choice of spectral peaks changes).
* ``burst()`` found no burst (it returned ``(-1, 0)``) unless the audio had a sampling rate of 16000 Hz,
  because it searched the original waveform with indices for the resampled one.
* ``sgram()`` with both ``ax`` and ``slice_time`` raised ``UnboundLocalError``.  It now warns that the
  slice is not drawn when an axes is passed in.
* ``deltaF_norm()`` with both ``column`` and ``deltaF`` raised ``NameError``.  The ``deltaF`` is now used for
  every talker.  The docstring called ``column`` ``groupby`` and said that the function changes the
  dataframe in place and returns nothing, but it returns the dataframe (in place only without ``column``).
* ``get_f0_acd(test_time=...)`` raised ``NameError`` (``plt`` and ``best_c`` were not defined).
* ``split_speaker_df()`` raised ``NameError`` instead of warning when it found overlapping times.
* ``get_f0_srh()`` no longer changes its ``f0_range`` argument.  It lowered the top of
  the list that was passed in, and so of its default, which made later calls in the same
  session use a narrower range than the first call.

Added
~~~~~

* ``get_rms()`` documents its ``step`` and ``length`` parameters.
* ``mfcc()``, which computes mel frequency cepstral coefficients (c0 and c1 - c12 by default, every 10 ms, in a dataframe
  with the column names that ``mfcc_to_df()`` uses for Praat's MFCC), with options for the number of
  coefficients, the filterbank, liftering, delta and delta-delta coefficients and cepstral mean normalization.  It
  needs nothing but numpy, scipy, librosa and pandas, which phonlab already uses.
* ``lpcresidual()`` has a ``gain`` parameter (``'speech'``, the default, or ``None`` for the plain
  prediction error, which the LPC filters turn back into the audio, for use as the source in a
  source-filter resynthesis), and a ``normalize`` parameter (``False`` keeps the level of the residual
  instead of scaling its peak to 1).  ``gci()`` has the same ``gain`` parameter.
* ``mfcc()`` a new function to calculate melfrequency cepstral coefficients.
* ``IFC_formants()`` accepts a dict of speaker parameters as ``speaker``, for a speaker the three
  presets do not fit, and has ``length`` and ``step`` parameters.  ``ifc_speaker_params(n)``
  returns preset ``n`` as such a dict to start from.  Two quantities that were fixed inside the
  tracker are now keys of the dict with their old values as defaults: the extra 5500 Hz inverse
  filter of the male preset (``extra_upper_fs``, ``extra_upper_bws``) and the 200-6000 Hz range the
  estimates are clamped to (``fmin``, ``fmax``).  For vocal tracts far outside the human range
  (an elephant's, say) the key ``ref_f1`` -- the F1 of a neutral vowel, by default the dict's own F1
  expectation -- scales everything the method sized for speech: the 12 kHz analysis rate, the
  zero-crossing search windows, the f0-notch bandwidth, the 20 ms frame and the clamp.  The
  presets give exactly the same results as before.



0.1.0 (2026-11-09)
------------------

Version 0.0.70 was the last release in the 0.0.x series.

Breaking changes
~~~~~~~~~~~~~~~~

* **Spectra are now in true decibels.**  ``compute_sgram()`` and the other spectral
  functions computed ``10*log10(|X|)``, which is half the decibel value of an amplitude
  spectrum.  They now compute ``20*log10(|X|)``, so every dB value is **twice** as large as
  before.  This affects ``compute_sgram()`` and ``sgram()``, ``compute_cepstrogram()``,
  ``cepstral_smooth()``, ``CPP()`` and ``get_HNR()``.  Any
  threshold, floor, or reference value that you set in dB for these outputs must be
  doubled.
* **nasality() was rewritten.**

  - The parameters ``acoustic_spectrum``, ``smoothing_factor`` and ``target_fs`` were
    removed (analysis is always at 12000 Hz with a cepstrally smoothed spectrum).
  - Defaults changed: ``order`` 18 to -1 (chosen by ``choose_order()``), ``analysis_band``
    (80, 2500) to (100, 1200), ``length`` 0.04 to 0.03, and ``lift`` 0.0025 to 0.002.
  - The ``SCD`` (spectral cosine distance) column was replaced by ``SD`` (a spectral
    distance in dB).  Because of the new definition, **SD is lower for more nasal frames**.
  - There are new parameters ``index_smoothing``, ``calibration``, ``voicing_threshold``
    and ``reference``, and a new ``nas_index`` column that combines SD and a1h1 into a
    single index (larger means more nasal).
  - With no peak above the height limit for h1, ``a1h1`` is now NaN rather than an error.

* **RLPC_formants() gain changed.**  The first ``order`` residual samples of each frame
  are produced by the filter start-up and are not prediction errors.  They are now
  left out of the gain and of the residual scale used for the robust reweighting.  The
  ``gain`` column, and in some frames the formants, differ from 0.0.70.  A frame that
  started at a large sample value could have its gain inflated by about 8 dB,
  which showed as vertical lines in LPC spectrograms.  ``nasality()`` and
  ``sgram(type='lpc')`` use this function.
* ``TVLP_formants()`` has a new ``pre`` parameter placed after ``f0median``.  Code that
  passed ``max_bandwidth``, ``use_parallel`` or ``verbose`` by position must use
  keywords instead.
* ``cepstral_smooth()`` now raises ``ValueError`` if ``lift`` is shorter than one sample
  or longer than the cepstrum.

Added
~~~~~

* ``sgram()`` has a ``type`` parameter: ``'fft'`` (default, as before), ``'multitaper'``,
  ``'cepstral'``, ``'lpc'``, ``'mel'`` or ``'bark'``.  The grey-scale floor of the
  display is now taken from the 20th to 80th percentile of the values, and the default
  ``min_prop`` depends on the type.
* ``nasalance()``, which computes nasalance from a two-channel nasometer recording.
* ``TVLP_formants()`` has ``pre`` (pre-emphasis, default 0.95 as before) and ``min_freq``
  (lowest reported formant frequency, default ``None`` which keeps the old behavior of
  using ``f0median``).
* ``sine_synth()`` has a ``voicing_threshold`` parameter (default 0.8) that is passed to
  ``VAD()``.

Fixed
~~~~~

* ``gci_sedreams()`` and ``TVLP_formants()`` now find glottal closures when the F0 is very
  low (below about 30 Hz).  Results are unchanged when ``f0median`` is 100 Hz or more.
* ``lpcresidual()`` no longer produces an all-NaN residual, or a residual crushed to zero,
  when ``librosa.lpc`` returns unusable coefficients for a frame.  Valid frames are
  unchanged.
* ``choose_order()`` no longer fails when the sampling rate is 6000 Hz or less, and no
  longer analyzes a short or empty frame when the loudest point is near the start or end
  of the signal.
* ``TVLP_formants()`` no longer drops F1 when ``f0median`` is above F1 (use ``min_freq``).
* ``nasality()``: the ``nas_index`` sign is now as documented, and ``nasalance()`` no
  longer raises ``NameError``.

Changed
~~~~~~~

* ``cepstral_smooth()`` is 4-6 times faster, and ``nasality()`` is 3-4 times faster and
  uses about a quarter of the memory.  The numerical results of ``cepstral_smooth()`` are
  unchanged apart from float32 rounding.


0.0.70 and earlier
------------------

Releases before 0.1.0 are not described here.  See the commit history at
https://github.com/phonetics-projects/phonlab/commits/v0.0.70 .
