More detail: Pitch Tracking
===========================

Phonlab has several functions that measure the fundamental frequency
of voicing (f0).  This page shows how to call each one, which of its
parameters matter most, and how closely their results match f0
measured from the glottis with a laryngograph (electroglottograph,
EGG), and at what processing speed.

The trackers
------------

All of them take an array of audio samples and its sampling rate, and
return a dataframe with a ``sec`` column and an ``f0`` column,
measured every 5 ms by default.  Each gives an f0 value in nearly
every frame, voiced or not, so you may want to decide which frames are
voiced separately, for example with ``phon.add_voicing_info()``.
There are three basic strategies in pitch tracking (1) detect a
regularly repeating pattern in the audio waveform, (2) detect harmonic
peaks that are spaced at integer multiples of the fundamental
frequency, and (3) detect a high quefrency peak in the speech
cepstrum.

.. list-table::
   :class: wrap-table
   :header-rows: 1
   :widths: 24 34 42

   * - Method
     - How to call it
     - notes
   * -
     - **Waveform repetition**
     -
   * - Autocorrelation (Boersma, 1993)
     - ``df = phon.get_f0(x, fs)``
     - ``f0_range``, [63, 400] by default.  It also returns a harmonics-to-noise ratio.
   * - 
     - **Harmonic spacing**
     -
   * - Subharmonic summation (Hermes, 1988; Sun, 2002)
     - ``df = phon.get_f0_shs(x, fs)``
     - ``f0_range``, None - chosen for the talker by default.  ``length`` is 60 ms
       when the top of the range is below
       250 Hz and 40 ms otherwise.  It also returns the subharmonic to harmonic ratio.
   * - Approximate common denominator (Allik et al., 1984)
     - ``df = phon.get_f0_acd(x, fs)``
     - ``f0_range``, [60, 400] by default.  A frame with fewer than two spectral peaks gets no f0 (NaN).  It
       also returns H1-H2 and a harmonicity measure.
   * - Summation of residual harmonics (Drugman & Alwan, 2011)
     - ``df = phon.get_f0_srh(x, fs)``
     - ``f0_range``, [60, 400] by default.  It finds harmonics in the LPC residual.
   * -
     - **Cepstral peak**
     -
   * - Cepstral peak prominence (Hillenbrand & Houde, 1996)
     - ``df = phon.CPP(x, fs)``
     - ``f0_range``, None - chosen for the talker by default.  In addition to f0, it also returns the cepstral peak prominence.
   * - Harmonics-to-noise ratio by cepstrum (de Krom, 1993)
     - ``df = phon.HNR(x, fs)``
     - ``f0_range``, [64, 400] by default.  In addition to f0, it returns HNR over two frequency bands.

Settings that describe the talker
---------------------------------

The main setting for tracking f0 is the ``f0_range``.  The function
``get_f0_range()`` chooses the range from a talker's speech: it keeps
the low limit at 60 Hz and puts the high limit at 1.75 times the 75th
percentile of f0.  It measures f0 with ``get_f0_shs()`` in a sample of
speech from near the middle of long audio (10 s of voiced speech.  All
of the functions above choose the range this way if you pass
``f0_range=None`` and if the audio buffer is long enough (it can take
as much as 40 seconds to yield 10 s of voiced speech).  One way to use
``get_f0_range()`` with many small audio files from a talker is to
concatenate enough of them to get 10 seconds of voiced speech.


.. code-block:: Python

    f0_range = phon.get_f0_range(x, fs)          # once for this talker
    df = phon.get_f0_acd(x, fs, f0_range=f0_range)


When you analyze many files or chunks of audio from one talker, you
can call it once and pass the same range to every call.  In a noisy
recording it can go badly wrong: see :ref:`pitch-noise` below.

Measuring performance
---------------------

**Data.** We measured performance on two databases with a laryngograph signal recorded along with the speech:

* **FDA**, the Fundamental Frequency Determination Algorithm evaluation database from the Centre for Speech
  Technology Research, University of Edinburgh (Bagshaw et al., 1993;
  https://www.cstr.ed.ac.uk/research/projects/fda/).  One man and one woman each read 50 English sentences,
  sampled at 20 kHz.  The database comes with f0 values measured from the laryngograph, which are the
  reference here (25,710 voiced frames, 332 s of audio).
* **ASCCD**, the Annotated Speech Corpus of Chinese Discourse, of the
  Phonetics Laboratory, Institute of Linguistics, Chinese Academy of
  Social Sciences (Li et al. 2000).  Ten speakers of Standard Mandarin
  (5 women, 5 men) read discourse passages in a studio, with a
  laryngograph, sampled at 16 kHz.  The reference F0 for the
  performance tests was determined from the laryngograph signal by
  ``phon.egg_to_oq()``.  Four files per speaker, chosen at random,
  were scored (119,605 voiced frames, about 23 minutes of audio).

**Measures.**  Only voiced frames were scored.  Each cell of the tables has four
numbers:

* **RMSE**: the root mean square difference from the reference f0 value, in Hz.  Lower is better.
* **r**: the correlation of measured f0 with the reference f0.  Higher is better.
* **Gross errors**: the percentage of frames where measured f0 differed by more than 20% from the reference f0.  Lower is better.
* **Time**: milliseconds of processing per second of audio, on an Apple M1 Pro laptop.  Choosing the range is
  not included; ``get_f0_range()`` took about 5 ms per second of FDA audio, once per talker.

Only ``f0_range`` differs between the three columns:

* **[60, 400]**: the same range for every talker and function.  (This is not the default of every function;
  see the table above.)
* **auto**: the range that ``get_f0_range()`` chooses from a concatenation of the talker's audio files
  (for FDA, [60, 241] for the man and [60, 488] for the woman).
* **ideal**: the range with the lowest RMSE for each talker and function, found by trying multiples of both
  limits of the automatic range.  It shows what could be gained with a better choice of range.
  
FDA
~~~

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 30 30 30

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_shs()``
     - **18.8 / 0.97 / 2.6 / 3.9**
     - **19.8 / 0.96 / 2.9 / 5.0**
     - **13.1 / 0.98 / 1.8 / 4.0**
   * - ``get_f0_acd()``
     - 22.0 / 0.95 / 4.2 / 11
     - 20.5 / 0.96 / 4.0 / 11
     - 14.7 / 0.98 / 3.1 / 10
   * - ``get_f0_srh()``
     - 26.0 / 0.94 / 4.4 / 46
     - 20.0 / 0.96 / 3.7 / 46
     - 15.8 / 0.98 / 3.1 / 44
   * - ``HNR()``
     - 30.6 / 0.91 / 5.8 / 9.9
     - 25.9 / 0.94 / 5.4 / 9.9
     - 14.7 / 0.98 / 3.2 / 9.2
   * - ``get_f0()``
     - 34.6 / 0.89 / 7.1 / 14
     - 35.8 / 0.89 / 7.0 / 14
     - 14.9 / 0.98 / 3.1 / 8.3
   * - ``CPP()``
     - 59.9 / 0.71 / 9.6 / 8.6
     - 37.0 / 0.88 / 7.3 / 8.7
     - 18.1 / 0.97 / 4.5 / 8.6

ASCCD
~~~~~~~~~~~~~~~

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 30 30 30

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_shs()``
     - **21.5 / 0.96 / 3.7 / 1.7**
     - **20.7 / 0.96 / 3.7 / 2.1**
     - **19.7 / 0.96 / 3.5 / 2.1**
   * - ``HNR()``
     - 24.3 / 0.94 / 4.6 / 6.7
     - 23.4 / 0.95 / 4.5 / 6.6
     - 20.5 / 0.96 / 4.3 / 6.6
   * - ``get_f0_acd()``
     - 27.4 / 0.92 / 6.6 / 9.1
     - 26.1 / 0.93 / 6.4 / 9.0
     - 22.6 / 0.95 / 5.6 / 9.0
   * - ``get_f0_srh()``
     - 31.5 / 0.90 / 5.7 / 45
     - 26.5 / 0.93 / 4.7 / 45
     - 24.2 / 0.94 / 4.4 / 44
   * - ``get_f0()``
     - 44.0 / 0.82 / 8.7 / 12
     - 36.5 / 0.88 / 8.0 / 12
     - 27.7 / 0.92 / 5.7 / 7.7
   * - ``CPP()``
     - 54.1 / 0.75 / 8.7 / 7.4
     - 43.1 / 0.84 / 6.8 / 7.4
     - 24.2 / 0.94 / 5.1 / 7.3

.. _pitch-noise:

FDA with babble noise
~~~~~~~~~~~~~~~~~~~~~

Here babble noise was mixed into each FDA file at a signal-to-noise ratio of +10 dB, with
``phon.add_noise(x, fs, 'babble', snr=10)``.  The automatic and ideal ranges were found on the noisy audio.
``add_noise()`` sets the signal-to-noise ratio as peak(RMSspeech)/peak(RMSnoise).

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 30 30 30

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_shs()``
     - **73.1 / 0.57 / 31.4 / 3.7**
     - 72.7 / 0.58 / 31.3 / 4.7
     - **21.8 / 0.95 / 9.1 / 4.5**
   * - ``HNR()``
     - 72.0 / 0.52 / 35.5 / 9.5
     - 66.8 / 0.61 / 34.7 / 9.6
     - 27.0 / 0.93 / 14.9 / 8.8
   * - ``get_f0()``
     - 87.7 / 0.43 / 44.4 / 13
     - 87.3 / 0.44 / 44.4 / 13
     - 24.7 / 0.94 / 11.7 / 8.0
   * - ``get_f0_srh()``
     - 79.2 / 0.34 / 39.7 / 46
     - **62.3 / 0.61 / 28.4 / 46**
     - 27.5 / 0.93 / 13.4 / 44
   * - ``CPP()``
     - 94.4 / 0.32 / 46.5 / 8.5
     - 69.8 / 0.60 / 42.2 / 8.4
     - 36.2 / 0.88 / 24.4 / 8.3
   * - ``get_f0_acd()``
     - 82.2 / 0.30 / 49.3 / 13
     - 80.3 / 0.34 / 48.6 / 13
     - 25.3 / 0.94 / 15.1 / 12

In this much noise every function makes many gross errors.  The **auto** range had as many or slightly fewer
than [60, 400] (``get_f0_srh()`` gained the most), and ranges chosen from the clean audio did no better, with
gross errors of 26 to 49%.  Only the ideal ranges, which are much narrower (for the woman, a lower limit of
180 Hz and upper limits of 305 to 349 Hz), brought the number of gross errors down to 9 to 24%.  This
suggests that the user should carefully hand-select f0_range for speech in noise, and even then none of the
pitch trackers will be as accurate as they are in the quiet.

What to use
~~~~~~~~~~~

* For f0 in quiet recordings, ``get_f0_shs()`` had the fewest gross errors on both databases and was the
  fastest. This tracker is thus the one chosen for use in ``get_f0_range``.
* Give the functions the talker's range.  It helped most where [60, 400] was far from the talker's range,
  especially with ``CPP()``.  The automatic range does not always beat [60, 400]: for the FDA woman,
  whose automatic upper limit is 488 Hz, several functions did a little worse with it, and ``CPP()``
  clearly worse, as it did with the women of the ASCCD.  In noisy
  recordings, set ``f0_range`` yourself, as narrowly as you can, or at least choose it from a quiet
  recording of the same talker.
* ``get_f0_acd()`` gives no f0 in 2 to 3% of the voiced frames of clean speech; its errors are measured on the
  others.
* ``get_f0_shs()`` uses a longer window for low pitched voices, which is needed to measure subharmonics.  Its
  ``shr`` column has not been validated as a detector of creaky voice.

Limits of this study
--------------------

* The talkers are 12 adults reading in a quiet room.  Nothing here shows how the trackers do with children or
  conversation, and the noise test has two talkers and one kind of noise.
* The ideal ranges were chosen on the frames that were then scored.
* The ``shr_threshold`` of ``get_f0_shs()`` was chosen on these two databases, so its results are optimistic.
* In the ASCCD table the reference comes from phonlab's ``egg_to_oq()``, which has errors of its own.
  Compared with the f0 values of the FDA database, it differs by 12 Hz RMSE, with 1.4% gross errors.

The scripts ``test/bench_fda_grid.py`` and ``test/bench_asc_grid.py`` in the
`repository <https://github.com/phonetics-projects/phonlab>`_ compute these results.

References
----------

J. Allik, M. Mihkla, and J. Ross (1984). Comment on "Measurement of pitch in speech: An implementation of
Goldstein's theory of pitch perception". `J. Acoust. Soc. Am.`, 75(6), 1855-1857.

P. Bagshaw, S. Hiller, and M. Jack (1993). Enhanced pitch tracking and the processing of F0 contours for
computer aided intonation teaching. `Proc. Eurospeech 1993`, 1003-1006.
https://doi.org/10.21437/Eurospeech.1993-241

P. Boersma (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio
of a sampled sound. `Proceedings of the Institute of Phonetic Sciences`, 17, 97-110.

T. Drugman and A. Alwan (2011). Joint robust voicing detection and pitch estimation based on residual
harmonics. `Interspeech 2011`, 1973-1976.

D. Hermes (1988). Measurement of pitch by subharmonic summation. `J. Acoust. Soc. Am.`,
83(1), 257-264.
   
J. Hillenbrand and R. Houde (1996). Acoustic correlates of breathy vocal quality: dysphonic voices and
continuous speech. `Journal of Speech and Hearing Research`, 39, 311-321.

D. Hirst (2012). The analysis by synthesis of speech melody: from data to models.
`Journal of Speech Sciences`, 1(1), 55-83.

G. de Krom (1993). A cepstrum-based technique for determining a harmonics-to-noise ratio in speech signals.
`Journal of Speech and Hearing Research`, 36, 254-266.

Li AJ, Lin MC, Chen XX, Zu YQ, Sun GH, Hua W., Yin ZG, & Yan YZ (2000) Speech corpus of Chinese discourse and the phonetic research. `6th ICSLP 2000`, ISCA Archive http://www.isca-speech.org/archive.

X. Sun (2002). Pitch determination and voice quality analysis using subharmonic-to-harmonic ratio.
`ICASSP 2002`, I-333-I-336.
