Pitch Tracking
==============

phonlab has several functions that measure the fundamental frequency of voicing (f0).  This page shows how to
call each one, which of its parameters matter most, and how closely they match f0 measured from the glottis
with a laryngograph (electroglottograph, EGG), and at what processing speed.

The trackers
------------

All of them take an array of audio samples and its sampling rate, and return a dataframe with a ``sec`` column
and an ``f0`` column, measured every 5 ms by default.  Each gives an f0 value in nearly every frame, voiced or
not, so decide which frames are voiced separately, for example with ``phon.VAD()``.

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
     - ``f0_range``, [60, 400] by default.  It works on the residual of an LPC inverse filter.
   * - Approximate common denominator (Allik et al., 1984)
     - ``df = phon.get_f0_acd(x, fs)``
     - ``f0_range``, [60, 400] by default.  A frame with fewer than two spectral peaks gets no f0 (NaN).  It
       also returns H1-H2 and a probability of voicing.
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
of the functions above choose it this way if you pass ``f0_range=None``.

.. code-block:: Python

    f0_range = phon.get_f0_range(x, fs)          # once for this talker
    df = phon.get_f0_acd(x, fs, f0_range=f0_range)

Give it speech from one talker, with at least 2 seconds of voicing; with less it returns [60, 400] and warns.
When you analyze many files or chunks of audio from one talker, call it once and pass the same range to every
call.  In a noisy recording it can go badly wrong: see :ref:`pitch-noise` below.

How accurate and how fast
-------------------------

**Data.** Two databases with a laryngograph signal recorded along with the speech:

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

**Measures.**  Only frames that the reference calls voiced are scored.  Each cell of the tables has four
numbers:

* **RMSE**: the root mean square difference from the reference, in Hz.  Lower is better.
* **r**: the correlation with the reference.  Higher is better.
* **Gross errors**: the percentage of frames more than 20% from the reference.  Lower is better.
* **Time**: milliseconds of processing per second of audio, on an Apple M1 Pro laptop.  Choosing the range is
  not included; ``get_f0_range()`` takes about 6 to 7 ms per second of audio, once per talker.

Only ``f0_range`` differs between the three columns:

* **[60, 400]**: the same range for every talker and function.  (This is not the default of every function;
  see the table above.)
* **auto**: the range that ``get_f0_range()`` chooses from all of the talker's files.
* **ideal**: the range with the lowest RMSE for each talker and function, found by trying multiples of both
  limits of the automatic range.  It shows what could be gained with a better choice of range.  Finding it
  needs a reference, which you don't have in practice.

FDA
~~~

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 27 27 27

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_shs()``
     - 18.8 / 0.97 / 2.6 / 3.4
     - 18.6 / 0.97 / 2.9 / 4.3
     - 12.6 / 0.98 / 1.8 / 3.4
   * - ``get_f0_srh()``
     - 26.0 / 0.94 / 4.4 / 44
     - 19.2 / 0.96 / 3.6 / 43
     - 15.5 / 0.98 / 3.0 / 42
   * - ``get_f0_acd()``
     - 22.0 / 0.95 / 4.2 / 10
     - 19.0 / 0.97 / 3.8 / 10
     - 14.8 / 0.98 / 3.1 / 10
   * - ``HNR()``
     - 30.6 / 0.91 / 5.8 / 9.2
     - 23.8 / 0.95 / 5.1 / 9.2
     - 14.7 / 0.98 / 3.2 / 8.5
   * - ``CPP()``
     - 59.9 / 0.71 / 9.6 / 8.2
     - 27.7 / 0.93 / 6.4 / 8.2
     - 17.1 / 0.97 / 4.4 / 8.1
   * - ``get_f0()``
     - 34.6 / 0.89 / 7.1 / 14
     - 32.2 / 0.91 / 6.8 / 14
     - 14.6 / 0.98 / 3.0 / 8.3

Chinese (ASCCD)
~~~~~~~~~~~~~~~

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 27 27 27

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_shs()``
     - 21.5 / 0.96 / 3.7 / 1.6
     - 20.4 / 0.96 / 3.8 / 2.1
     - 19.7 / 0.96 / 3.5 / 2.3
   * - ``HNR()``
     - 24.3 / 0.94 / 4.5 / 6.6
     - 21.2 / 0.96 / 4.4 / 6.5
     - 20.6 / 0.96 / 4.2 / 6.5
   * - ``get_f0_srh()``
     - 31.5 / 0.90 / 5.7 / 44
     - 25.1 / 0.94 / 4.6 / 43
     - 24.0 / 0.94 / 4.4 / 43
   * - ``CPP()``
     - 54.1 / 0.75 / 8.7 / 7.2
     - 29.3 / 0.92 / 5.7 / 7.2
     - 24.3 / 0.94 / 5.2 / 7.3
   * - ``get_f0_acd()``
     - 27.4 / 0.92 / 6.6 / 8.7
     - 24.4 / 0.94 / 6.1 / 8.5
     - 22.8 / 0.95 / 5.7 / 8.5
   * - ``get_f0()``
     - 44.0 / 0.82 / 8.7 / 12
     - 33.0 / 0.90 / 7.7 / 12
     - 27.7 / 0.92 / 5.7 / 7.6

.. _pitch-noise:

FDA with babble noise
~~~~~~~~~~~~~~~~~~~~~

Here babble noise was mixed into each FDA file at a signal-to-noise ratio of +5 dB, with
``phon.add_noise(x, fs, 'babble', snr=5)``.  The automatic and ideal ranges were found on the noisy audio.

.. list-table:: RMSE (Hz) / r / gross errors (%) / time (ms per second of audio)
   :class: wrap-table
   :header-rows: 1
   :widths: 19 27 27 27

   * - Function
     - [60, 400]
     - auto
     - ideal
   * - ``get_f0_srh()``
     - 84.6 / 0.22 / 49.3 / 44
     - 92.6 / 0.07 / 59.2 / 43
     - 31.8 / 0.90 / 21.0 / 42
   * - ``CPP()``
     - 100.7 / 0.25 / 54.3 / 8.8
     - 88.6 / 0.20 / 61.9 / 8.8
     - 35.4 / 0.88 / 25.3 / 8.7
   * - ``get_f0_shs()``
     - 87.6 / 0.39 / 47.8 / 3.7
     - 105.3 / 0.06 / 63.5 / 5.9
     - 68.7 / 0.57 / 38.9 / 4.6
   * - ``HNR()``
     - 81.3 / 0.40 / 45.7 / 10
     - 94.6 / 0.13 / 63.8 / 10
     - 32.5 / 0.90 / 22.4 / 8.6
   * - ``get_f0()``
     - 99.3 / 0.26 / 58.0 / 13
     - 107.7 / 0.07 / 66.8 / 13
     - 31.6 / 0.90 / 20.0 / 7.9
   * - ``get_f0_acd()``
     - 88.5 / 0.16 / 60.2 / 13
     - 94.7 / 0.02 / 69.7 / 13
     - 61.0 / 0.64 / 39.7 / 12

In this much noise every function makes many gross errors.  ``get_f0_range()`` did harm here: it took the
noise for voicing and set the woman's upper limit at about 207 Hz, below her median f0 of 250 Hz, so the
**auto** column is worse than [60, 400].  With the ranges chosen from the clean audio instead, gross errors
were 44 to 58%, the same as or a little lower than with [60, 400].  Only the ideal ranges, which are much
narrower (180 to 290 Hz for the woman with most functions), brought them down to 20 to 40%.

What to use
~~~~~~~~~~~

* For f0 in quiet recordings, ``get_f0_shs()`` had the fewest gross errors on both databases and was the
  fastest.
* Give the functions the talker's range.  It helped most where [60, 400] was far from the talker's range,
  especially with ``CPP()`` and ``get_f0()``.  In noisy recordings, set ``f0_range`` yourself, as narrowly as
  you can, or at least choose it from a quiet recording of the same talker.
* ``get_f0_acd()`` gives no f0 in 2 to 3% of the voiced frames of clean speech; its errors are measured on the
  others.
* ``get_f0_shs()`` uses the longer window for low pitched voices, which is needed to measure subharmonics.  Its
  ``shr`` column has not been validated as a detector of creaky voice, and can be high in a regular voice.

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
