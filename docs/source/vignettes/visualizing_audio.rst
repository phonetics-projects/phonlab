Visualizing Audio
=================

This page shows how to open a sound file, prepare the audio, and look
at it as a waveform and as a spectrogram.  You can type the code into a
Jupyter notebook, one block at a time.  See :doc:`../getting_started`
if you have not installed phonlab yet.

The first time you run some of these functions they are slow to
respond, while code is compiled for use in the notebook.

Setting up
----------

.. code-block:: python

    import importlib.resources
    import numpy as np
    import matplotlib.pyplot as plt
    from IPython.display import Audio
    import phonlab as phon

    AUDIO = importlib.resources.files('phonlab') / 'data' / 'example_audio'

``AUDIO`` is the folder of example sound files that is installed with
phonlab.  You can also open any sound file that you have on your own
computer.


Opening a sound file
--------------------

.. code-block:: python

    x, fs = phon.loadsig(AUDIO / 'sf3_cln.wav', chansel=[0])
    print(f'{len(x)} samples, sampling rate {fs}, duration {len(x)/fs:.4f} s')

::

    39629 samples, sampling rate 16000, duration 2.4768 s

``x`` is an array of audio samples and ``fs`` is the number of samples
per second.  ``chansel=[0]`` takes the first (left) channel.  Without
it, ``loadsig()`` returns every channel of the file, so always choose a
channel when you want a single array.

Listen to the audio in the notebook with:

.. code-block:: python

    Audio(x, rate=fs)


Preparing the audio
-------------------

``prep_audio()`` can be used to change the sampling rate, scale the amplitude, and/or
apply preemphasis (a boost of the high frequencies).

.. code-block:: python

    y, fs_y = phon.prep_audio(x, fs, target_fs=12000)
    print(f'{len(y)} samples, sampling rate {fs_y}, duration {len(y)/fs_y:.4f} s')

::

    29722 samples, sampling rate 12000, duration 2.4768 s

The number of samples changed, and the duration did not.  Say what
``target_fs`` you want: the default resamples to 32000 Hz.  Here we
gave the results new names, ``y`` and ``fs_y``, so that we do not mix up
an array of samples with the wrong sampling rate.


Looking at the waveform
-----------------------

``display_wave()`` plots amplitude as a function of time.

.. code-block:: python

    phon.display_wave(y, fs_y)

.. image:: ../images/vignettes/viz_waveform.png
   :alt: waveform of the whole sound file

Choose part of the file with ``start`` and ``end`` (in seconds).  Other
arguments, such as ``color``, are passed on to matplotlib's ``plot()``.

.. code-block:: python

    phon.display_wave(y, fs_y, start=1.0, end=1.5, color='teal')

.. image:: ../images/vignettes/viz_waveform_part.png
   :alt: half a second of the waveform, plotted in teal

You can also make the plot yourself with matplotlib, which gives you
control over every detail.

.. code-block:: python

    time_axis = np.arange(len(y)) / fs_y   # the time in seconds of each sample
    plt.figure(figsize=(12, 2.5))
    plt.plot(time_axis, y, color='black')
    plt.xlabel('Time (sec)')
    plt.ylabel('Amplitude')

.. image:: ../images/vignettes/viz_waveform_matplotlib.png
   :alt: the waveform plotted with matplotlib


Making a spectrogram
--------------------

``sgram()`` plots a spectrogram.  It resamples and preemphasizes the
audio for you, so give it the audio as you loaded it.

.. code-block:: python

    phon.sgram(x, fs, start=0.1, end=0.95)

.. image:: ../images/vignettes/viz_sgram.png
   :alt: wide band spectrogram

To listen to the same stretch of audio:

.. code-block:: python

    Audio(x[int(0.1*fs):int(0.95*fs)], rate=fs)


Changing the spectrogram
~~~~~~~~~~~~~~~~~~~~~~~~

The default is a wide band spectrogram (``band='wb'``), which shows
formants and the individual pulses of the vocal folds.  A narrow band
spectrogram shows the harmonics of the voice.

.. code-block:: python

    phon.sgram(x, fs, start=0.1, end=0.95, band='nb')

.. image:: ../images/vignettes/viz_sgram_nb.png
   :alt: narrow band spectrogram

``tf`` is the top frequency (8000 Hz by default), ``cmap`` is the name
of a matplotlib `color map
<https://matplotlib.org/stable/gallery/color/colormap_reference.html>`_,
and ``font_size`` sets the size of the labels.

.. code-block:: python

    phon.sgram(x, fs, start=0.1, end=0.95, tf=5000, cmap='magma_r', font_size=18)

.. image:: ../images/vignettes/viz_sgram_options.png
   :alt: spectrogram up to 5000 Hz in color with large labels

``slice_time`` adds a spectral slice, the spectrum at one point in time.

.. code-block:: python

    phon.sgram(x, fs, start=0.1, end=0.95, slice_time=0.4)

.. image:: ../images/vignettes/viz_sgram_slice.png
   :alt: spectrogram with a spectral slice at 0.4 seconds

Add ``save_name='my_spectrogram.png'`` to save a figure in a file.  The
`documentation for sgram() <../acoustphon.html#phonlab.sgram>`_ lists
all of the options.


A waveform and a spectrogram together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``display_wave()`` and ``sgram()`` can both draw into matplotlib axes
that you provide with ``ax``.

.. code-block:: python

    fig, (top, bottom) = plt.subplots(2, 1, height_ratios=[1, 3])
    phon.display_wave(x, fs, start=0.1, end=0.95, ax=top)
    phon.sgram(x, fs, start=0.1, end=0.95, ax=bottom)
    top.set_xlim(bottom.get_xlim())

.. image:: ../images/vignettes/viz_wave_sgram.png
   :alt: a waveform above its spectrogram


Other kinds of spectrogram
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``type`` argument chooses how the spectrogram is computed:
``'fft'`` (the default), ``'multitaper'``, ``'cepstral'``, ``'lpc'``,
``'mel'``, or ``'bark'``.  For example, a linear prediction (LPC)
spectrogram shows a smooth spectrum in which the formants stand out.

.. code-block:: python

    phon.sgram(x, fs, start=0.1, end=0.95, type='lpc')

.. image:: ../images/vignettes/viz_sgram_lpc.png
   :alt: LPC spectrogram


Getting the numbers with typed_sgram()
--------------------------------------

``typed_sgram()`` computes the same kinds of spectrogram, and returns
the numbers without plotting them.  This is the function that
``sgram()`` uses.  Use it when you want to do your own calculations, or
make your own figure.

.. warning::

   **Prepare the audio before you call** ``typed_sgram()``.  Unlike
   ``sgram()``, it analyzes the samples exactly as you give them, with
   no resampling and no preemphasis.  With ``type='lpc'``, audio with a
   high sampling rate, such as 44100 or 48000 Hz, can make the robust
   linear prediction (RLPC) calculation blow up.  You may see overflow
   warnings, and then
   ``ValueError: array must not contain infs or NaNs``.

   Downsample and preemphasize first, and give it a single channel:

   .. code-block:: python

       y, fs_y = phon.prep_audio(x, fs, target_fs=12000, preemph=0.94)

The example file ``im_twelve.wav`` was recorded at 48000 Hz, so we
prepare it first.  A sampling rate of 12000 Hz gives a spectrum up to
6000 Hz.

.. code-block:: python

    x2, fs2 = phon.loadsig(AUDIO / 'im_twelve.wav', chansel=[0])
    y2, fs_y2 = phon.prep_audio(x2, fs2, target_fs=12000, preemph=0.94)

    ts, f, Sxx, ylabel, win = phon.typed_sgram(y2, fs_y2, type='lpc', length=None)
    print(Sxx.shape)   # (number of frequencies, number of times)

::

    (4097, 985)

The arguments are the audio, its sampling rate, the ``type``, and the
``length`` of the analysis window in seconds.  ``length=None`` asks for
the usual window of an ``'lpc'`` or ``'cepstral'`` spectrogram.  For
``'fft'`` you must give a number, such as 0.008 (wide band) or 0.04
(narrow band).

It returns:

* ``ts``: the time of each spectrum, in seconds
* ``f``: the frequencies
* ``Sxx``: the spectrogram, in decibels
* ``ylabel``: a label for the frequency axis
* ``win``: the length of the analysis window, in seconds

With those you can make your own figure.  Here we compare three kinds
of spectrogram of the same audio.

.. code-block:: python

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout='constrained')

    for ax, kind, length in zip(axes, ['fft', 'cepstral', 'lpc'], [0.008, None, None]):
        ts, f, Sxx, ylabel, win = phon.typed_sgram(y2, fs_y2, type=kind, length=length)
        floor = np.percentile(Sxx, 20)    # values below this are white
        ax.pcolormesh(ts, f, Sxx, cmap='Greys', vmin=floor, shading='auto')
        ax.set_title(kind)
        ax.set_ylabel(ylabel)

    axes[-1].set_xlabel('Time (sec)')

.. image:: ../images/vignettes/viz_typed_sgram.png
   :alt: FFT, cepstrally smoothed and LPC spectrograms of the same audio


Things to try
-------------

* Open a sound file of your own.  Check its sampling rate and how many
  channels it has.
* Make a waveform plot of just one word.
* Compare wide band and narrow band spectrograms of a vowel with a
  rising pitch.
* Use ``typed_sgram()`` to plot the spectrum at one point in time.
  ``Sxx[:, i]`` is the spectrum at time ``ts[i]``.
