Pitch Tracking
==============

Phonlab has several functions that measure the fundamental frequency of voicing (f0).  This page shows how to
call each one, which of its parameters matter most, and how closely they match f0 measured from the glottis
with a laryngograph (electroglottograph, EGG), and at what processing speed.

The trackers
------------

All of them take an array of audio samples and its sampling rate, and return a dataframe with a ``sec`` column
and an ``f0`` column, measured every 5 ms by default.  Each gives an f0 value in nearly every frame, voiced or
not, so decide which frames are voiced separately, for example with ``phon.add_voicing_info()``.

.. list-table::
   :class: wrap-table
   :header-rows: 1
   :widths: 20 36 44

   * - Method
     - How to call it
     - Important parameters
   * - Autocorrelation (Boersma, 1993)
     - ``df = phon.get_f0(x, fs)``
     - ``f0_range``, [63, 400] by default.  It also returns a harmonics-to-noise ratio.
   * - Summation of residual harmonics (Drugman & Alwan, 2011)
     - ``df = phon.get_f0_srh(x, fs)``
     - ``f0_range``, [60, 400] by default.  It finds harmonics in the LPC residual.
   * - Approximate common denominator (Allik et al., 1984)
     - ``df = phon.get_f0_acd(x, fs)``
     - ``f0_range``, [60, 400] by default.  A frame with fewer than two spectral peaks gets no f0 (NaN).  It
       also returns H1-H2 and a harmonicity measure.
   * - Subharmonic-to-harmonic ratio (Sun, 2002)
     - ``df = phon.get_f0_shs(x, fs)``
     - ``f0_range``, chosen for the talker by default.  ``length`` is 60 ms when the top of the range is below
       250 Hz and 40 ms otherwise.  ``shr_threshold`` (0.2): raise it if you find pitch halving, lower it if
       you find doubling.  It also returns ``shr``.
   * - Cepstral peak (Hillenbrand & Houde, 1996)
     - ``df = phon.CPP(x, fs)``
     - ``f0_range``, chosen for the talker by default.  It also returns the cepstral peak prominence, ``cpp``.
   * - Harmonics-to-noise ratio by cepstrum (de Krom, 1993)
     - ``df = phon.HNR(x, fs)``
     - ``f0_range``, [64, 400] by default.  It is mainly a voice quality measure, and returns ``HNR``.

Settings that describe the talker
---------------------------------

The main setting is ``f0_range``.  ``get_f0_range()`` chooses it from a talker's speech: it keeps the low limit
at 60 Hz and puts the high limit at 1.5 times the 75th percentile of f0 (the upper limit of Hirst, 2012).  All
of the functions above choose the range this way if you pass ``f0_range=None``.

.. code-block:: Python

    f0_range = phon.get_f0_range(x, fs)          # once for this talker
    df = phon.get_f0_acd(x, fs, f0_range=f0_range)

Give ``get_f0_range()`` speech from one talker, with at least 2
seconds of voicing; with less it returns [60, 400] and warns.  When
you analyze many files or chunks of audio from one talker, you can
call it once and pass the same range to every call.  In a noisy
recording it can go badly wrong: see :ref:`pitch-noise` below.

Measuring performance
---------------------

**Data.** We measured performance on two databases with a laryngograph signal recorded along with the speech:

* **FDA**, the Fundamental Frequency Determination Algorithm evaluation database of the Centre for Speech
  Technology Research, University of Edinburgh (Bagshaw et al., 1993;
  https://www.cstr.ed.ac.uk/research/projects/fda/).  One man and one woman each read 50 English sentences,
  sampled at 20 kHz.  The database comes with f0 values measured from the laryngograph, which are the
  reference here (25,710 voiced frames, 332 s of audio).
* **ASCCD**, the Annotated Speech Corpus of Chinese Discourse, of the Phonetics Laboratory, Institute of
  Linguistics, Chinese Academy of Social Sciences.  Ten speakers of Standard Mandarin (5 women, 5 men) read
  discourse passages in a studio, with a laryngograph, sampled at 16 kHz.  It has no f0 reference, so f0 from
  ``phon.egg_to_oq()`` on the laryngograph channel, in the frames it finds voiced, is the reference.  Four
  files per speaker, chosen at random, were scored (119,605 voiced frames, about 23 minutes of audio).

**Measures.**  Only voiced frames were scored.  Each cell of the tables has four
numbers:

* **RMSE**: the root mean square difference from the reference f0 value, in Hz.  Lower is better.
* **r**: the correlation of measured f0 with the reference f0.  Higher is better.
* **Gross errors**: the percentage of frames where measured f0 was more than 20% from the reference f0.  Lower is better.
* **Time**: milliseconds of processing per second of audio, on an Apple M1 Pro laptop.  Choosing the range is
  not included; ``get_f0_range()`` takes about 6 to 7 ms per second of audio, once per talker.

Only ``f0_range`` differs between the three columns:

* **[60, 400]**: the same range for every talker and function.  (This is not the default of every function;
  see the table above.)
* **auto**: the range that ``get_f0_range()`` chooses from a concatenation of the talker's audio files.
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
     - **18.8 / 0.97 / 2.6 / 3.4**
     - **18.6 / 0.97 / 2.9 / 4.3**
     - **12.6 / 0.98 / 1.8 / 3.4**
   * - ``get_f0_acd()``
     - 22.0 / 0.95 / 4.2 / 10
     - 19.0 / 0.97 / 3.8 / 10
     - 14.8 / 0.98 / 3.1 / 10
   * - ``get_f0_srh()``
     - 26.0 / 0.94 / 4.4 / 44
     - 19.2 / 0.96 / 3.6 / 43
     - 15.5 / 0.98 / 3.0 / 42
   * - ``HNR()``
     - 30.6 / 0.91 / 5.8 / 9.2
     - 23.8 / 0.95 / 5.1 / 9.2
     - 14.7 / 0.98 / 3.2 / 8.5
   * - ``get_f0()``
     - 34.6 / 0.89 / 7.1 / 14
     - 32.2 / 0.91 / 6.8 / 14
     - 14.6 / 0.98 / 3.0 / 8.3
   * - ``CPP()``
     - 59.9 / 0.71 / 9.6 / 8.2
     - 27.7 / 0.93 / 6.4 / 8.2
     - 17.1 / 0.97 / 4.4 / 8.1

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
     - **21.5 / 0.96 / 3.7 / 1.6**
     - **20.4 / 0.96 / 3.8 / 2.1**
     - **19.7 / 0.96 / 3.5 / 2.3**
   * - ``HNR()``
     - 24.3 / 0.94 / 4.5 / 6.6
     - 21.2 / 0.96 / 4.4 / 6.5
     - 20.6 / 0.96 / 4.2 / 6.5
   * - ``get_f0_acd()``
     - 27.4 / 0.92 / 6.6 / 8.7
     - 24.4 / 0.94 / 6.1 / 8.5
     - 22.8 / 0.95 / 5.7 / 8.5
   * - ``get_f0_srh()``
     - 31.5 / 0.90 / 5.7 / 44
     - 25.1 / 0.94 / 4.6 / 43
     - 24.0 / 0.94 / 4.4 / 43
   * - ``get_f0()``
     - 44.0 / 0.82 / 8.7 / 12
     - 33.0 / 0.90 / 7.7 / 12
     - 27.7 / 0.92 / 5.7 / 7.6
   * - ``CPP()``
     - 54.1 / 0.75 / 8.7 / 7.2
     - 29.3 / 0.92 / 5.7 / 7.2
     - 24.3 / 0.94 / 5.2 / 7.3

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
     - **73.1 / 0.57 / 31.4 / 3.4**
     - 100.7 / 0.15 / 54.1 / 5.5
     - 32.3 / 0.90 / 13.1 / 4.3
   * - ``HNR()``
     - 72.0 / 0.52 / 35.5 / 9.5
     - 90.5 / 0.23 / 54.7 / 10
     - 26.6 / 0.93 / 15.3 / 8.7
   * - ``get_f0()``
     - 87.7 / 0.43 / 44.4 / 13
     - 100.9 / 0.19 / 56.8 / 13
     - **24.8 / 0.94 / 11.6 / 7.9**
   * - ``get_f0_srh()``
     - 79.2 / 0.34 / 39.7 / 44
     - 88.8 / 0.20 / 50.4 / 43
     - 26.7 / 0.93 / 13.8 / 42
   * - ``CPP()``
     - 94.4 / 0.32 / 46.5 / 8.5
     - 83.4 / 0.32 / 52.5 / 8.5
     - 34.1 / 0.89 / 21.4 / 8.4
   * - ``get_f0_acd()``
     - 82.2 / 0.30 / 49.3 / 13
     - 91.3 / 0.12 / 60.5 / 13
     - 30.0 / 0.91 / 17.1 / 11

In this much noise every function makes many gross errors.  ``get_f0_range()`` did harm here: it took
the noise for voicing and set the woman's upper limit at 231 Hz, below her median f0 of 250 Hz, so the
**auto** column has more gross errors than [60, 400].  With the ranges chosen from the clean audio instead,
gross errors were 31 to 47%, the same as or a little lower than with [60, 400].  Only the ideal ranges, which
are much narrower (for the woman, lower limits of 150 to 180 Hz and upper limits of 277 to 323 Hz), brought
the number of gross errors down to 12 to 21%.  This suggests that the user should carefully hand-select
f0_range for speech in noise, and even then that the none of the pitch trackers will be as accurate as they
they are in the quiet.

What to use
~~~~~~~~~~~

* For f0 in quiet recordings, ``get_f0_shs()`` had the fewest gross errors on both databases and was the
  fastest. This tracker is thus the one chosen for use in ``get_f0_range``.
* Give the functions the talker's range.  It helped most where [60, 400] was far from the talker's range,
  especially with ``CPP()`` and ``get_f0()``.  In noisy recordings, set ``f0_range`` yourself, as narrowly as
  you can, or at least choose it from a quiet recording of the same talker.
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

P. Bagshaw, S. Hiller, and M. Jack (1993). Enhanced pitch tracking and the processing of F0 contours for
computer aided intonation teaching. `Proc. Eurospeech 1993`, 1003-1006.
https://doi.org/10.21437/Eurospeech.1993-241

P. Boersma (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio
of a sampled sound. `Proceedings of the Institute of Phonetic Sciences`, 17, 97-110.

G. de Krom (1993). A cepstrum-based technique for determining a harmonics-to-noise ratio in speech signals.
`Journal of Speech and Hearing Research`, 36, 254-266.

T. Drugman and A. Alwan (2011). Joint robust voicing detection and pitch estimation based on residual
harmonics. `Interspeech 2011`, 1973-1976.

J. Allik, M. Mihkla, and J. Ross (1984). Comment on "Measurement of pitch in speech: An implementation of
Goldstein's theory of pitch perception". `J. Acoust. Soc. Am.`, 75(6), 1855-1857.

J. Hillenbrand and R. Houde (1996). Acoustic correlates of breathy vocal quality: dysphonic voices and
continuous speech. `Journal of Speech and Hearing Research`, 39, 311-321.

D. Hirst (2012). The analysis by synthesis of speech melody: from data to models.
`Journal of Speech Sciences`, 1(1), 55-83.

X. Sun (2002). Pitch determination and voice quality analysis using subharmonic-to-harmonic ratio.
`ICASSP 2002`, I-333-I-336.
