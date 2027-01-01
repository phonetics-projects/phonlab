Making Acoustic Measurements
============================

This page shows how to measure the fundamental frequency (f0) of the
voice, vowel formants, fricative spectra, and the time of a stop
release burst.  It follows on from :doc:`visualizing_audio`.

Setting up
----------

.. code-block:: python

    import importlib.resources
    import numpy as np
    import matplotlib.pyplot as plt
    import parselmouth
    import phonlab as phon

    AUDIO = importlib.resources.files('phonlab') / 'data' / 'example_audio'

    x, fs = phon.loadsig(AUDIO / 'sf3_cln.wav', chansel=[0])

`Parselmouth <https://parselmouth.readthedocs.io>`_ gives us `Praat
<https://www.fon.hum.uva.nl/praat/>`_ in Python.  It is installed with
phonlab.


Measuring f0
------------

``get_f0_shs()`` is one of several pitch trackers in phonlab.
``f0_range`` gives the lowest and highest f0, in Hz, that it will
consider.

.. code-block:: python

    f0df = phon.get_f0_shs(x, fs, f0_range=[60, 400])
    print(f0df.head())

.. code-block:: text

         sec          f0        rms       shr
    0  0.020  162.363857 -13.038828  0.000000
    1  0.025  112.736717 -14.373816  0.000000
    2  0.030  112.736717 -13.699307  0.000000
    3  0.035  144.985075 -11.769861  0.779039
    4  0.040  144.985075  -9.921537  0.413910

The result is a `pandas <https://pandas.pydata.org>`_ dataframe, a
table with one row for each frame of audio.  ``sec`` is the time of the
frame.  ``f0df.f0`` or ``f0df['f0']`` is the column of f0 values.


Keeping the voiced frames
~~~~~~~~~~~~~~~~~~~~~~~~~

A pitch tracker reports a number even where there is no voicing.
``add_voicing_info()`` finds the voiced frames, and replaces the values
in the columns that you name with NaN ("not a number") in the other
frames.  It also adds the probability of voicing, ``probv``, and a
``voiced`` column that is True or False.

.. code-block:: python

    f0df = phon.add_voicing_info(x, fs, f0df, voiced_only=['f0'])
    print(f0df.loc[f0df.voiced, ['sec', 'f0', 'probv', 'voiced']].head())
    print(f'median f0: {f0df.f0.median():.1f} Hz')

.. code-block:: text

          sec          f0     probv  voiced
    35  0.195  249.016321  0.621025    True
    37  0.205  233.837056  0.991167    True
    38  0.210  230.914092  0.996274    True
    39  0.215  228.027666  0.997453    True
    40  0.220  225.177320  0.998119    True
    median f0: 193.6 Hz


Plotting f0 on a spectrogram
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``sgram()`` returns the plot axes first.  ``twinx()`` makes a second
frequency axis on top of it, for the f0 values.

.. code-block:: python

    ax1, f, t, Sxx = phon.sgram(x, fs)
    ax2 = ax1.twinx()
    ax2.plot(f0df.sec, f0df.f0, 'r.')
    ax2.set_ylim(0, 400)
    ax2.set_ylabel('f0 (Hz)', size=14)

.. image:: ../images/vignettes/acm_f0.png
   :alt: spectrogram with the f0 trace in red


Comparing with Praat
~~~~~~~~~~~~~~~~~~~~

``pitch_to_df()`` turns a Praat Pitch object into a dataframe like the
ones that phonlab makes.

.. code-block:: python

    snd = parselmouth.Sound(str(AUDIO / 'sf3_cln.wav'))
    f0_praat = phon.pitch_to_df(snd.to_pitch())

    plt.figure(figsize=(12, 3))
    plt.plot(f0df.sec, f0df.f0, 'ro', label='phonlab')
    plt.plot(f0_praat.sec, f0_praat.f0, 'b.', label='Praat')
    plt.xlabel('Time (sec)')
    plt.ylabel('f0 (Hz)')
    plt.legend()

.. image:: ../images/vignettes/acm_f0_praat.png
   :alt: f0 measured by phonlab and by Praat

:doc:`pitch_tracking` describes the other pitch trackers, and how
accurate they are.


Measuring vowel formants
------------------------

``LPC_formants()`` measures formants by linear predictive coding.  We
remove the measurements in voiceless frames in the same way as for f0.

.. code-block:: python

    fmdf = phon.LPC_formants(x, fs)
    fmdf = phon.add_voicing_info(x, fs, fmdf, voiced_only=['F1', 'F2', 'F3', 'F4'])
    print(fmdf.loc[fmdf.voiced, ['sec', 'F1', 'F2', 'F3']].head().round(3))

.. code-block:: text

          sec       F1        F2        F3
    18  0.195  780.385  1415.020  2680.516
    19  0.205  735.170  1357.559  2712.441
    20  0.215  753.746  1392.781  2747.372
    21  0.225  782.401  1491.237  2633.711
    22  0.235  791.369  1502.803  2568.774


Plot the formants as dots on the spectrogram.  ``tf=6000`` shows
frequencies up to 6000 Hz.

.. code-block:: python

    ax, f, t, Sxx = phon.sgram(x, fs, tf=6000, cmap='Blues')
    for name in ['F1', 'F2', 'F3', 'F4']:
        ax.plot(fmdf.sec, fmdf[name], 'r.')

.. image:: ../images/vignettes/acm_formants.png
   :alt: spectrogram with formants marked by red dots


Comparing with Praat
~~~~~~~~~~~~~~~~~~~~

In Praat you set ``maximum_formant`` to suit the talker: about 5000 Hz
for men, 5500 Hz for women, and higher for children.

.. code-block:: python

    formant = snd.to_formant_burg(maximum_formant=5500)
    fm_praat = phon.formant_to_df(formant, 4)
    fm_praat = phon.add_voicing_info(x, fs, fm_praat, voiced_only=['F1', 'F2', 'F3', 'F4'])

    ax, f, t, Sxx = phon.sgram(x, fs, tf=6000)
    for name in ['F1', 'F2', 'F3', 'F4']:
        ax.plot(fmdf.sec, fmdf[name], 'ro')
        ax.plot(fm_praat.sec, fm_praat[name], 'b.')
    ax.legend(ax.lines[-2:], ['LPC', 'Praat'], loc='upper right')

.. image:: ../images/vignettes/acm_formants_praat.png
   :alt: formants from phonlab in red and from Praat in blue

:doc:`tracking_formants` compares the formant trackers in phonlab, and
explains how to set them for a talker.


Measuring fricatives
--------------------

``fricative()`` measures the spectrum in a short window (20 ms by
default) centered on a time that you choose.  It reports the "spectral
moments" (Forrest et al., 1988): center of gravity (``COG``), standard
deviation (``SD``), ``skew`` and ``kurtosis``.  It also reports the
frequency of the main peak, ``Fm``, and other fricative measures
suggested by Shadle (2023; Shadle et al., 2023): the amplitude at the
main peak (``Am``), the frequency and amplitude of a second major peak
(``Fsec`` and ``Asec``), and an amplitude difference that is a measure
of sibilance (``AmpD``).

First, find a fricative.  ``slice_time`` shows the spectrum at one
point in time; in this example at 0.62 s (note the dotted line).

.. code-block:: python

    phon.sgram(x, fs, slice_time=0.62)

.. image:: ../images/vignettes/acm_slice.png
   :alt: spectrogram with a spectral slice in a fricative

Prepare the audio with preemphasis, and keep its sampling rate
(``target_fs=None``).  Then measure.

.. code-block:: python

    y, fs_y = phon.prep_audio(x, fs, target_fs=None, preemph=0.94)
    result = phon.fricative(y, fs_y, 0.62)

    print(f'main peak {result.Fm:.0f} Hz, center of gravity {result.COG:.0f} Hz')

    plt.plot(result.freq, result.spec, color='black')
    plt.axvline(result.Fm, color='red', label='Fm')
    plt.axvline(result.COG, color='green', label='COG')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB)')
    plt.legend()

.. code-block:: text

    main peak 3875 Hz, center of gravity 4727 Hz

.. image:: ../images/vignettes/acm_fricative.png
   :alt: a fricative spectrum with lines at the main peak and center of gravity

To measure several fricatives, loop over their times.

.. code-block:: python

    for t in [0.49, 0.62, 2.235]:
        result = phon.fricative(y, fs_y, t)
        print(f'time {t}: Fm {result.Fm:.0f} Hz, COG {result.COG:.0f} Hz, SD {result.SD:.0f} Hz')

.. code-block:: text

    time 0.49: Fm 4211 Hz, COG 5109 Hz, SD 1773 Hz
    time 0.62: Fm 3875 Hz, COG 4727 Hz, SD 1859 Hz
    time 2.235: Fm 6203 Hz, COG 5259 Hz, SD 1948 Hz


Finding a stop release burst
----------------------------

``burst()`` looks for a stop release burst between two times.  It
returns the time of the best candidate and a score.  The time is -1 if
it finds none.  Prepare the audio as shown here, which is how the audio
used to develop ``burst()`` was prepared.

.. code-block:: python

    x2, fs2 = phon.loadsig(AUDIO / 'im_twelve.wav', chansel=[0])
    y2, fs_y2 = phon.prep_audio(x2, fs2, target_fs=16000, fix_polarity=True)

    t1, t2 = 0.0, 0.5    # the part of the file to search, in seconds
    burst_time, score = phon.burst(y2, fs_y2, t1, t2)
    print(f'burst at {burst_time:.3f} s')

    ax, f, t, Sxx = phon.sgram(x2, fs2, start=0, end=1.0)
    ax.axvline(burst_time, color='red')

.. code-block:: text

    burst at 0.269 s

.. image:: ../images/vignettes/acm_burst.png
   :alt: spectrogram with a red line at the stop release burst


Things to try
-------------

* Plot the f0 values with red plus signs.
* ``get_f0()`` is another pitch tracker.  Compare it with ``get_f0_shs()``.
* Replace ``LPC_formants()`` with ``IFC_formants()``.  How do the
  results compare with Praat's?
* Which columns are in ``fmdf`` and ``fm_praat``?  (Try ``fmdf.columns``.)
* Measure another fricative.  How do ``Fm`` and ``COG`` change if you
  leave out the preemphasis?
* Find a burst in another part of ``im_twelve.wav``, or in a file of
  your own.


References
----------

Forrest, K., Weismer, G., Milenkovic, P. and Dougall, R.N. (1988)
Statistical analysis of word-initial voiceless obstruents: preliminary
data. *Journal of the Acoustical Society of America*, 84, 115-123.

Shadle, C. (2023) Alternatives to moments for characterizing fricatives:
Reconsidering Forrest et al. (1988). *Journal of the Acoustical Society
of America*, 153, 1412-1426. https://doi.org/10.1121/10.0017231

Shadle, C., Chen, W-R., Koenig, L.L. and Preston, J.L. (2023) Refining
and extending measures for fricative spectra, with special attention to
the high-frequency range. *Journal of the Acoustical Society of
America*, 154, 1932-1944. https://doi.org/10.1121/10.0021075
