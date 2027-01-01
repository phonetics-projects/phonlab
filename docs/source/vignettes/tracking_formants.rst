More detail: Tracking formants
==============================

phonlab has five formant trackers.  This page shows how to call each one, which of its parameters
matter most, and how accurately they match hand-corrected data, and at what processing speed.

The trackers
------------

All of them take an array of audio samples and its sampling rate, and return a dataframe with a
``sec`` column and columns ``F1``, ``F2``, ``F3``, ... (measured every 10 ms by default).

.. list-table::
   :class: wrap-table
   :header-rows: 1
   :widths: 18 36 46

   * - Method
     - How to call it
     - Important parameters
   * - Inverse Filter Control
     - ``df = phon.IFC_formants(x, fs, speaker=-1)``
     - ``speaker``: the size of the vocal tract.  0 = long (the default), 1 = medium, 2 = short,
       -1 = choose 0 or 1 with ``choose_speaker()``, or a dict of expected frequencies.
   * - Linear prediction
     - ``df = phon.LPC_formants(x, fs)``
     - ``order``: the number of LPC coefficients, for audio analyzed at 12000 Hz.  The default, -1,
       chooses it with ``choose_order()``.
   * - Robust linear prediction
     - ``df, A = phon.RLPC_formants(x, fs)``
     - ``order`` as above, and ``tf``, the top frequency of the analysis (6000 Hz).  It also returns
       the LPC coefficients, ``A``.
   * - Time-varying, quasi-closed-phase linear prediction
     - ``df = phon.TVLP_formants(x, fs)``
     - ``tf``, the top frequency, is 4000 Hz by default, and ``order`` is then 8.  F4 is often missing
       with these; use ``tf=6000`` if you need it.  ``f0median``, used to find glottal closures, is
       estimated if you do not give it.  ``min_freq`` is the lowest frequency reported as a formant.
   * - Differential-phase peak tracking
     - ``df = phon.DPPT_formants(x, fs, deltaF=deltaF)``
     - ``deltaF``: the expected spacing of the formants, used to number the spectral peaks (default
       1100 Hz).  ``choose_speaker()`` measures it.

Settings that describe the talker
---------------------------------

``choose_speaker()` returns both a ``speaker`` code for
``IFC_formants()`` and the talker's ``deltaF``.  Internally, the
function uses a call to ``RLPC_formants()`` over a stretch of audio to
derive these measures:

.. code-block:: Python

    speaker, deltaF = phon.choose_speaker(x, fs)
    df = phon.IFC_formants(x,fs,speaker=speaker)

Give it speech from one talker with a variety of vowels.  Both ``choose_speaker()`` and
``choose_order()`` measure a sample of speech from near the middle of long audio: they look in the
middle 20 s for 5 s of speech (frames where the ``probv`` of ``VAD()`` is above 0.9).  When you
analyze many files or chunks of audio from one talker, call it once
and pass the same value to every call.

With ``LPC_formants()`` and ``RLPC_formants()``, if you pass ``order = -1`` the functions will use the ``phon.choose_order()`` to choose the order. To use one order throughout, pass ``order``.

.. code-block:: Python

    order = phon.choose_order(x,fs)
    df = phon.RLPC_formants(x,fs,order=order)
    

How accurate and how fast
-------------------------

**Data.** The VTR database (Deng et al., 2006) was used to test the
formant trackers.  This database has 192 sentences read by 24 adults
(8 women, 16 men) from TIMIT, with formant tracks corrected by hand.
Only frames in vowels and diphthongs are scored (no semivowels or
glides).

**Measures**, as defined by Gowda et al. (2021), for each of F1, F2 and F3:

* **FDR**, formant detection rate: the percentage of frames in which the measured formant is within
  30% *and* within 300 Hz of the reference.  Higher is better.
* **FEE**, formant estimation error: the mean absolute difference from the reference in Hz, over all
  vowel frames, including those outside the FDR limits.  Lower is better.

**Time** is milliseconds of processing per second of audio, for single files of about 3 s, on an
Apple M1 Pro laptop, after the first call (which compiles code and is slower).  Expect other numbers
on other computers.

The calls are classified by the choice of their talker parameters:
"auto" means that ``choose_order()``, or ``choose_speaker()``, chooses
the setting for each file.  The "fixed" calls used a parameter value
selected to give the best performance possible with the same parameter
for each recording over the 162 sentences of the VTR *train* set.  The
"best" calls show the hypothetical maximum performance of a method --
what a method could do with the best setting chosen separately for
every file: the ``speaker`` or ``order`` whose formants have the
highest summed FDR on that file.  Finding the best setting requires
that we have reference formants, which we don't have in practice.
``DPPT_formants()`` has a continuous setting, and its "best" is
``deltaF`` from ``choose_speaker()``.

.. list-table::
   :class: wrap-table
   :header-rows: 2
   :widths: 40 25 23 12

   * - Call
     - FDR
     - FEE
     - Time
   * -
     - F1 / F2 / F3
     - F1 / F2 / F3
     - ms/s
   * - ``IFC_formants()`` - best
     - 93.8 / 96.9 / 94.4
     - 57 / 90 / 104
     - 17
   * - ``RLPC_formants()`` - best
     - 93.4 / 96.9 / 93.0
     - 54 / 89 / 127
     - 20
   * - ``IFC_formants(speaker=-1)`` - auto
     - 93.7 / 96.3 / 93.0
     - 57 / 94 / 113
     - 50
   * - ``RLPC_formants()`` - auto
     - 93.0 / 96.7 / 92.5
     - 55 / 89 / 130
     - 25
   * - ``LPC_formants()`` - best
     - 92.7 / 96.4 / 91.7
     - 56 / 95 / 140
     - 8
   * - ``IFC_formants(speaker=0)`` - fixed
     - 93.6 / 96.0 / 90.9
     - 57 / 96 / 124
     - 17
   * - ``LPC_formants()`` - auto
     - 92.5 / 96.2 / 91.1
     - 56 / 95 / 143
     - 11
   * - ``TVLP_formants()`` - best
     - 92.4 / 95.2 / 92.0
     - 65 / 105 / 121
     - 70
   * - ``RLPC_formants(order=12)`` - fixed
     - 92.3 / 95.8 / 91.1
     - 62 / 104 / 153
     - 20
   * - ``LPC_formants(order=12)`` - fixed
     - 91.7 / 95.4 / 90.0
     - 62 / 108 / 163
     - 8
   * - ``TVLP_formants()`` - fixed/defaults
     - 91.6 / 94.6 / 90.6
     - 69 / 114 / 134
     - 70
   * - ``DPPT_formants()`` - best: ``deltaF`` from ``choose_speaker()``
     - 92.0 / 87.5 / 83.2
     - 67 / 161 / 197
     - 66
   * - ``DPPT_formants(deltaF=1050)`` - fixed
     - 91.9 / 84.6 / 75.4
     - 67 / 184 / 266
     - 33

Women and men
~~~~~~~~~~~~~

In this table we show the formant detection rate (FDR) for the 8 women
(64 files) and 16 men (128 files), with automatic settings and with
the best setting chosen per file, and which setting was most often the
best:

.. list-table::
   :class: wrap-table
   :header-rows: 1
   :widths: 20 20 20 20 20

   * - Method
     - FDR F1 / F2 / F3, women
     - FDR F1 / F2 / F3, men
     - Usual best setting, women
     - Usual best setting, men
   * - IFC, automatic
     - 94.1 / 93.2 / 90.0
     - 93.4 / 97.9 / 94.5
     - --
     - --
   * - IFC - best
     - 94.3 / 94.8 / 93.6
     - 93.5 / 97.9 / 94.8
     - ``speaker`` 0 or 1 (31 files each of 64)
     - ``speaker`` 0 (all 128)
   * - RLPC, automatic
     - 94.2 / 94.5 / 90.2
     - 92.4 / 97.8 / 93.7
     - --
     - --
   * - RLPC - best
     - 94.8 / 94.5 / 90.3
     - 92.7 / 98.0 / 94.3
     - ``order`` 12 (50 of 64)
     - ``order`` 14 (78 of 128)
   * - LPC, automatic
     - 94.2 / 93.6 / 88.5
     - 91.7 / 97.6 / 92.4
     - --
     - --
   * - LPC - best
     - 94.6 / 93.7 / 88.5
     - 91.8 / 97.7 / 93.4
     - ``order`` 12 (56 of 64)
     - ``order`` 14 (78 of 128)
   * - TVLP, default
     - 93.3 / 92.3 / 90.1
     - 90.8 / 95.7 / 90.8
     - --
     - --
   * - TVLP - best
     - 93.3 / 92.5 / 89.9
     - 91.9 / 96.6 / 93.0
     - ``order`` 8 (62 of 64)
     - ``order`` 8 (98 of 128)
   * - DPPT - best
     - 92.0 / 80.6 / 81.8
     - 91.9 / 90.9 / 83.9
     - ``deltaF`` 1154 Hz (median)
     - ``deltaF`` 982 Hz (median)

Fixed settings matter
~~~~~~~~~~~~~~~~~~~~~

The mean FDR of F1-F3 for each fixed setting:

.. list-table::
   :class: wrap-table
   :header-rows: 1

   * - ``order``
     - 8
     - 10
     - 12
     - 14
     - 16
     - 18
   * - LPC
     - 29.1
     - 70.6
     - 92.4
     - 90.5
     - 77.4
     - 57.7
   * - RLPC
     - 28.7
     - 70.5
     - 93.1
     - 92.6
     - 82.9
     - 65.6

.. list-table::
   :class: wrap-table
   :header-rows: 1

   * - TVLP ``order``
     - 6
     - 8
     - 10
     - 12
   * - mean FDR
     - 52.7
     - 92.3
     - 70.6
     - 44.1

.. list-table::
   :class: wrap-table
   :header-rows: 1

   * - IFC ``speaker``
     - 0
     - 1
     - 2
   * - mean FDR
     - 93.5
     - 82.4
     - 75.9

.. list-table::
   :class: wrap-table
   :header-rows: 1

   * - DPPT ``deltaF``
     - 950
     - 1000
     - 1050
     - 1100
     - 1150
     - 1200
     - 1250
   * - mean FDR
     - 83.0
     - 84.4
     - 84.0
     - 81.6
     - 76.9
     - 70.4
     - 64.5

What to use
~~~~~~~~~~~

* IFC, RLPC and LPC with automatic settings are close to each other, and are good general choices for
  adult speech.
* LPC is the fastest.  ``speaker=-1`` adds the cost of ``choose_speaker()``: about 0.5 s per call
  for long files, and about 30 ms per second of audio for files of 5 s or less.
* An LPC order that is wrong costs much more accuracy than the choice among these methods.
* DPPT reports peaks of a smoothed spectrum, so close formants are often merged into one.  That is
  why it scores lower on F2 and F3 when compared with vocal tract resonances.

Comparing with published results
--------------------------------

Gowda et al. (2021, Table 3) report the same performance measures on
the VTR database for several other formant trackers.  They score
vowels and diphthongs separately, where the tables above pool them,
and analyze audio sampled at 8000 Hz for each tracker.  Their three
best or best-known trackers:

.. list-table::
   :class: wrap-table
   :header-rows: 1
   :widths: 30 20 20

   * - Tracker
     - FDR F1 / F2 / F3
     - FEE F1 / F2 / F3
   * - DNN-QCP-FBCOV, vowels
     - 94.2 / 94.2 / 90.6
     - 57 / 105 / 136
   * - DNN-QCP-FBCOV, diphthongs
     - 94.5 / 95.2 / 93.0
     - 62 / 109 / 120
   * - DeepFormants, vowels
     - 92.7 / 93.7 / 91.0
     - 82 / 113 / 135
   * - DeepFormants, diphthongs
     - 93.2 / 93.8 / 90.6
     - 85 / 112 / 133
   * - KARMA, vowels
     - 92.6 / 89.0 / 74.5
     - 57 / 150 / 251
   * - KARMA, diphthongs
     - 92.5 / 92.3 / 76.5
     - 63 / 129 / 240
   * - ``IFC_formants(speaker=-1)``
     - 93.7 / 96.3 / 93.0
     - 57 / 94 / 113


Limits of this study
--------------------

* The talkers are adults reading sentences in quiet.  Nothing here shows how the trackers do with
  children, noise, or other kinds of speech.
* The reference tracks started from LPC analysis and were then corrected by hand, which may favor
  LPC-based methods.
* The rules in ``choose_order()`` and ``choose_speaker()`` were tuned
  on the VTR sentences, some of them in this test set, so the
  automatic results are a little optimistic.

The script ``test/bench_formant_trackers.py`` in the
`repository <https://github.com/phonetics-projects/phonlab>`_ computes these results from the
`VTR database <https://github.com/phonetics-projects/VTRFormants>`_.

References
----------

L. Deng, X. Cui, R. Pruvenok, J. Huang, S. Momen, Y. Chen, and A. Alwan (2006). A database of vocal
tract resonance trajectories for research in speech processing. `ICASSP 2006`.

D. Gowda, B. Bollepalli, S. R. Kadiri, and P. Alku (2021). Formant tracking using quasi-closed phase
forward-backward linear prediction analysis and deep neural networks. `IEEE Access`.
https://doi.org/10.1109/ACCESS.2021.3126280
