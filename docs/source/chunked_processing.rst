Processing long audio files in chunks
=====================================

An interactive application should not make its user wait for a whole recording to be analyzed before it shows
anything.  This page shows how to scale a long recording once and then analyze it a piece (a "chunk") at a time,
so that the first results appear quickly and the rest follow.

Summary
-------

These rules are enough to write chunked code.  The rest of the page explains them.

1. Scale the **whole** recording once: ``y, fs = phon.prep_audio(x, fs, target_fs=None, fix_polarity=True)``.
2. Do **not** resample or preemphasize in that step.  Each analysis function does both, on one chunk at a time.
3. Cut chunks that overlap.  Start them on whole or half seconds.
4. Call each analysis function with ``scale=None`` (and ``fix_polarity=False``), where it has those parameters.
5. Choose once, for the whole recording, every setting that describes the talker or that a function would
   otherwise estimate from its input, and pass it to every chunk: ``order``, ``f0median``, ``f0_range``,
   ``deltaF``, ``speaker``, ``ratioGCI``.
   For ``gci()`` that includes ``f0median``.
6. Add the chunk's start time to ``sec``, and drop the rows that fall in the overlap.

Step by step
------------

1. Scale the whole recording
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import phonlab as phon

    x, fs = phon.loadsig("long_recording.wav", chansel=[0])
    y, fs = phon.prep_audio(x, fs, target_fs=None, fix_polarity=True)

``target_fs=None`` keeps the sampling rate.  Do not leave it out: the default resamples to 32000 Hz.
``preemph`` is 0 by default; leave it that way, or the audio will be preemphasized twice.  ``prep_audio()`` also
replaces samples that are exactly zero with very small random noise, so doing this once means that every later
analysis sees the same samples.

If there is no voicing in the recording, the search for the voiced peak takes longer.  Pass ``peak="absolute"``
to skip it.

2. Cut the recording into overlapping chunks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each chunk has a *core*, whose results are kept, and a margin on each side, whose results are thrown away.  The
margin gives the frames near the edges of the core the same audio that they would have in the whole recording.

.. code-block:: python

    def chunk_spans(n_samples, fs, core=10.0, pad=0.5):
        """Yield (start, stop, lo, hi) in samples.  Analyze [start:stop]; keep the results in [lo, hi)."""
        size, margin = int(core * fs), int(pad * fs)
        lo = 0
        while lo < n_samples:
            hi = lo + size
            if n_samples - hi < fs:        # join a last piece shorter than 1 s to this chunk
                hi = n_samples
            yield max(0, lo - margin), min(n_samples, hi + margin), lo, hi
            lo = hi

Keep ``core`` and ``pad`` multiples of 0.5 seconds.  Chunks then start at a whole number of samples at any
analysis rate, and on a frame boundary for the usual steps, so the frames of a chunk are the frames of the whole
recording.

3. Analyze each chunk and put the results together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    def in_chunks(func, y, fs, core=10.0, pad=0.5):
        """Yield the rows of func(chunk, fs) for each chunk, with times in the whole recording."""
        for start, stop, lo, hi in chunk_spans(len(y), fs, core, pad):
            df = func(y[start:stop], fs)
            df["sec"] += start / fs
            keep = df.sec >= lo / fs - 1e-6
            if hi < len(y):
                keep &= df.sec < hi / fs - 1e-6
            yield df[keep]

``in_chunks()`` is a generator, so the application can draw each piece as soon as it is ready:

.. code-block:: python

    import pandas as pd

    def pitch(chunk, fs):
        return phon.get_f0(chunk, fs, f0_range=[63, 400], scale=None)

    pieces = []
    for df in in_chunks(pitch, y, fs):
        pieces.append(df)
        update_plot(df)          # your application's drawing function
    f0 = pd.concat(pieces, ignore_index=True)

To keep the user interface responsive, run the loop in a background thread or process.

4. Settings that must be the same for every chunk
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A setting that is left at a fixed default is the same for every chunk.  Two kinds of setting are not safe:

* **Settings that a function estimates from its input** when you do not give them.  With ``order=-1`` the LPC
  order is chosen by ``choose_order()``, separately for each chunk.  ``gci()`` estimates ``f0median`` and
  ``ratioGCI``, and ``TVLP_formants()`` estimates ``f0median``.
* **Settings that you estimate from the audio**, such as ``f0median`` or ``deltaF`` in
  ``DPPT_formants()``.  Estimate them once, not once per chunk, or leave them at their defaults.

.. code-block:: python

    # LPC order for LPC_formants(): choose it from the first minute, at the analysis rate
    y12, fs12 = phon.prep_audio(y[:60 * fs], fs, target_fs=12000, preemph=0.94, scale=None)
    order = phon.choose_order(y12, fs12)

    def formants(chunk, fs):
        return phon.LPC_formants(chunk, fs, order=order, scale=None)

    # f0median and ratioGCI for gci(): estimate them from the first chunk
    start, stop, lo, hi = next(chunk_spans(len(y), fs))
    options = dict(scale=None, fix_polarity=False, normalize=False)
    first = phon.gci(y[start:stop], fs, **options)[0]
    f0median, ratio = first.attrs["f0median"], first.attrs["ratioGCI"]

    def closures(chunk, fs):
        return phon.gci(chunk, fs, f0median=f0median, ratioGCI=ratio, **options)[0]

Results that are not a DataFrame
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some functions return one value for each sample.  Cut off the margins by sample number:

.. code-block:: python

    import numpy as np

    pieces = []
    for start, stop, lo, hi in chunk_spans(len(y), fs):
        env, env_fs = phon.amplitude_envelope(y[start:stop], fs, scale=None)
        pieces.append(env[(lo - start) * env_fs // fs : (hi - start) * env_fs // fs])
    envelope = np.concatenate(pieces)

How much time does it save?
---------------------------

What the user of an interactive application notices is the time until the first results appear.

``TVLP_formants()`` and ``IFC_formants()`` use code that is compiled (or loaded from a cache) the first time it
runs, which can take several seconds.  Do that when the application starts, so that the first chunk does not
have to wait for it:

.. code-block:: python

    phon.tvlp_warmup_numba()
    phon.ifc_warmup_numba()

The times below are for a 10 minute recording sampled at 44100 Hz, measured on an Apple M1 Pro computer, with 10 second
chunks and 0.5 second margins, after the compiled code had been loaded.  "First results" includes the 0.14 s
that it takes to scale the whole recording.  Your times will differ.

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Function
     - Whole recording
     - First results, in chunks
     - All chunks
   * - ``TVLP_formants()``
     - 90 s
     - 1.4 s
     - 73 s
   * - ``get_f0()``
     - 64 s
     - 0.46 s
     - 20 s
   * - ``HNR()``
     - 32 s
     - 0.70 s
     - 34 s
   * - ``get_f0_acd()``
     - 22 s
     - 0.46 s
     - 20 s
   * - ``IFC_formants()``
     - 7.4 s
     - 0.28 s
     - 8.8 s
   * - ``LPC_formants()``
     - 5.2 s
     - 0.23 s
     - 5.5 s
   * - ``VAD()``
     - 2.5 s
     - 0.19 s
     - 3.2 s
   * - ``mfcc()``
     - 1.3 s
     - 0.16 s
     - 1.5 s

The first results arrive in under 1.5 seconds in every case, between 8 and 140 times sooner than the whole
analysis.  The total time is usually a little longer in chunks, because the margins are analyzed twice.
``get_f0()`` and ``TVLP_formants()`` were faster in chunks.  Resampling one chunk at a time is a small part of
the gain: resampling the whole recording takes a fraction of a second.

Which functions need the whole recording to be scaled first?
------------------------------------------------------------

By default most analysis functions scale their input to its own peak.  Applied to chunks, that gives each chunk a
different gain, so anything that depends on level jumps at the chunk boundaries.  Scale the whole recording once
(step 1) and pass the options in this table.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Function
     - Pass to each chunk
     - What depends on the level
   * - ``get_f0()``, ``get_f0_acd()``, ``get_f0_shs()``
     - ``scale=None``
     - the ``rms`` column
   * - ``get_f0_srh()``
     - ``scale=None, fix_polarity=False``
     - the ``rms`` column
   * - ``CPP()``, ``VAD()``, ``cepstral_smooth()``, ``amplitude_envelope()``
     - ``scale=None``
     - the returned levels
   * - ``HNR()``
     - ``scale=None, fix_polarity=False``
     - the returned values
   * - ``mfcc()``
     - ``scale=None`` (and leave ``cmn=False``)
     - ``c0``
   * - ``sgram()``
     - ``scale=None``
     - the dB levels
   * - ``Audspec.make_zgram()``, ``vocode()``
     - ``scale=None``
     - the output level (not tested in chunks)
   * - ``RLPC_formants()``
     - ``scale=None, fix_polarity=False``
     - the ``gain`` column
   * - ``nasality()``
     - ``scale=None, fix_polarity=False`` (and ``calibration="fixed"``)
     - the ``gain`` column
   * - ``lpcresidual()``
     - ``scale=None, fix_polarity=False, normalize=False``
     - the residual
   * - ``gci()``
     - ``scale=None, fix_polarity=False, normalize=False, f0median=..., ratioGCI=...``
     - ``soe``

These give frequencies that do not depend on the level, but still pass the options shown, to avoid needless work:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Pass to each chunk
   * - ``LPC_formants()``
     - ``scale=None, order=...``
   * - ``TVLP_formants()``
     - ``scale=None, fix_polarity=False, order=...``, one value of ``f0median``
   * - ``IFC_formants()``
     - one value of ``speaker``.  It has no ``scale`` parameter.
   * - ``DPPT_formants()``
     - one value of ``deltaF``.  It has no ``scale`` parameter.

These do not rescale their input, so give them the scaled recording (or a piece of it) as it is:
``compute_sgram()``, ``compute_mel_sgram()``, ``compute_mt_sgram()``, ``compute_cepstrogram()`` and
``get_rms()`` (keep its default ``scale=False``; ``scale=True`` measures relative to the loudest frame of the
chunk).  ``burst()``, ``fricative()`` and ``tandem_fric()`` measure one place in the recording, so they do not
need chunking.

``nasalance()`` reads a file itself and cannot be given chunks.

How closely do chunked results match?
-------------------------------------

Each function was run on a 24 second, 16000 Hz recording (one example sentence repeated at different levels),
whole and in 5 second chunks with 0.5 second margins, using the options above.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Chunked compared with whole
   * - ``get_f0()``, ``get_f0_acd()``, ``get_rms()``, ``CPP()``, ``HNR()``, ``mfcc()``, ``cepstral_smooth()``,
       ``amplitude_envelope()``, ``compute_cepstrogram()``, ``compute_sgram()``, ``compute_mel_sgram()``,
       ``IFC_formants()``, ``LPC_formants()``, ``RLPC_formants()``, ``DPPT_formants()``, ``lpcresidual()``,
       ``gci()``, ``TVLP_formants(qcp=False, f0median=...)``
     - the same (within rounding)
   * - ``get_f0_shs()``
     - same ``f0``; ``shr`` differs by up to 0.012 in under 1% of frames
   * - ``get_f0_srh()``
     - under 1% of frames differ, some with a different ``f0``: it uses the median F0 of its input
   * - ``VAD()``
     - same voicing decisions; small differences in ``probv`` and ``amp`` in a few percent of frames
   * - ``nasality()``
     - formants the same; ``nas_index``, which is smoothed over its input, typically differs by 0.001 (at most about 0.02)
   * - ``TVLP_formants()`` (default ``qcp=True``)
     - **differs.**  After the first chunk, F2 differed by about 35 Hz in the median frame.  Its ``gci()`` step
       estimates ``ratioGCI`` from each chunk and ``TVLP_formants()`` has no parameter to fix it.  Use
       ``qcp=False``, with one value of ``f0median``, if chunked and whole-file results must agree.
