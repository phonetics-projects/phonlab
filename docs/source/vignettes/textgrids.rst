Working with TextGrids
======================

A Praat TextGrid records where the words, phones, or other units begin
and end in a sound file.  This page shows how to read a TextGrid into a
table, choose times for measurements, take measurements at those times,
and plot the results.  It follows on from :doc:`acoustic_measurements`.

Setting up
----------

.. code-block:: python

    import importlib.resources
    import pandas as pd
    import matplotlib.pyplot as plt
    import phonlab as phon

    AUDIO = importlib.resources.files('phonlab') / 'data' / 'example_audio'


Measuring first
---------------

We start by measuring the formants of a whole file, and saving them in a
CSV (comma separated values) file.  You can "measure once" like this,
and then try out different analyses without measuring again.

.. code-block:: python

    x, fs = phon.loadsig(AUDIO / 'im_twelve.wav', chansel=[0])
    fmdf = phon.IFC_formants(x, fs, speaker=1)

    fmdf.to_csv('im_twelve_formants.csv', index=False)

The file is written in your current folder.  You can open it with a
spreadsheet program.


Reading a TextGrid
------------------

``tg_to_df()`` reads a TextGrid and returns a pandas dataframe for each
tier.  ``tiersel`` chooses the tiers that you want, by name.

.. code-block:: python

    phone_df, word_df = phon.tg_to_df(AUDIO / 'im_twelve.TextGrid', tiersel=['phone', 'word'])

    print(phone_df.head())

.. code-block:: text

             t1        t2 phone
    0  0.000000  0.035047    sp
    1  0.035047  0.152974    ay
    2  0.152974  0.213045     m
    3  0.213045  0.361099     t
    4  0.361099  0.398940     w

Each row is one labeled interval: ``t1`` is the time where it starts,
``t2`` the time where it ends, and the third column, named for the
tier, is the label.  ``print(word_df.head())`` shows the word tier.


Putting the tiers together
~~~~~~~~~~~~~~~~~~~~~~~~~~

``merge_tiers()`` adds to each phone the word that contains it.  The
times of the words get the suffix ``_wd``, and here we drop them.

.. code-block:: python

    textgrid_df = phon.merge_tiers(inner_df=phone_df, outer_df=word_df, suffixes=['', '_wd'])
    textgrid_df = textgrid_df.drop(columns=['t1_wd', 't2_wd'])

    print(textgrid_df.head())

.. code-block:: text

             t1        t2 phone    word
    0  0.000000  0.035047    sp      sp
    1  0.035047  0.152974    ay     I'm
    2  0.152974  0.213045     m     I'm
    3  0.213045  0.361099     t  twelve
    4  0.361099  0.398940     w  twelve


Adding the context
~~~~~~~~~~~~~~~~~~

``add_context()`` adds columns with the labels that come before and
after each one.  ``nprev`` and ``nnext`` say how many.

.. code-block:: python

    textgrid_df = phon.add_context(textgrid_df, 'phone', nprev=1, nnext=1)

    print(textgrid_df.head())

.. code-block:: text

             t1        t2 prev_phone1 phone next_phone1    word
    0  0.000000  0.035047                sp          ay      sp
    1  0.035047  0.152974          sp    ay           m     I'm
    2  0.152974  0.213045          ay     m           t     I'm
    3  0.213045  0.361099           m     t           w  twelve
    4  0.361099  0.398940           t     w          eh  twelve


Plotting a TextGrid
-------------------

``make_figure()`` makes a figure with panels stacked on one time axis.
The list gives their relative heights.  Here there are panels for the
words, the phones, the waveform and the spectrogram.

.. code-block:: python

    fig, [words_ax, phones_ax, wave_ax, spec_ax] = phon.make_figure([1, 1, 1.5, 6])

    phon.display_wave(x, fs, ylabel='', font_size=8, ax=wave_ax)
    phon.sgram(x, fs, ax=spec_ax)

    phon.plot_tier(phone_df, ax=phones_ax, fontsize=18,
                   mark_in_plot=[spec_ax], span_time=0.5)
    phon.plot_tier(word_df, ax=words_ax, fontsize=18)

.. image:: ../images/vignettes/tg_figure.png
   :alt: words, phones, waveform and spectrogram on one time axis

``mark_in_plot`` draws the phone boundaries on the spectrogram, and
``span_time`` shades the interval that contains that time (0.5 s).  Give
``start`` and ``end`` (in seconds) to each function to plot only part of
a file.  ``plot_tier()`` uses the font Doulos SIL for phonetic symbols,
if you have it; ``fontname`` chooses another.


Choosing measurement times
--------------------------

Often we want measurements only of certain sounds, at certain places in
them.  First choose the rows.  Here we take the vowels.

.. code-block:: python

    vowels = ['ay', 'eh', 'iy', 'aa', 'aw']
    vowels_df = textgrid_df[textgrid_df.phone.isin(vowels)].copy()
    vowels_df['vowel_dur'] = (vowels_df.t2 - vowels_df.t1) * 1000    # duration in milliseconds

    print(vowels_df[['phone', 'word', 't1', 't2', 'vowel_dur']].head())

.. code-block:: text

       phone     word        t1        t2   vowel_dur
    1     ay      I'm  0.035047  0.152974  117.926649
    5     eh   twelve  0.398940  0.574179  175.238422
    12    iy      you  1.159698  1.270775  111.076821
    14    aa  talking  1.405795  1.592111  186.315276
    19    aw    about  1.799457  1.976042  176.584591

``explode_intervals()`` then picks times inside each interval.  The list
gives the times as proportions of the duration, and the result has one
row for each time, in the column ``obs_t``.  ``obs_id`` records which
proportion it is.

.. code-block:: python

    vowels_df = phon.explode_intervals([0.2, 0.5, 0.8], ts=['t1', 't2'], df=vowels_df)

    print(vowels_df[['phone', 'word', 'obs_t', 'obs_id']].head(6))

.. code-block:: text

      phone    word     obs_t  obs_id
    1    ay     I'm  0.058633     0.2
    1    ay     I'm  0.094011     0.5
    1    ay     I'm  0.129389     0.8
    5    eh  twelve  0.433988     0.2
    5    eh  twelve   0.48656     0.5
    5    eh  twelve  0.539131     0.8


Adding phonetic features
~~~~~~~~~~~~~~~~~~~~~~~~

You can add information about each phone by merging with another table.
Here is a small table of manner classes.  You could keep a larger one in
a CSV file and read it with ``pd.read_csv()``.  List each phone only
once, or the merge will repeat rows.

.. code-block:: python

    classes = pd.DataFrame({
        'phone':  ['t', 'm', 'n', 'l', 'w', 'v', 'ay', 'eh', 'iy', 'aa', 'aw'],
        'manner': ['stop', 'nasal', 'nasal', 'liquid', 'glide', 'fricative',
                   'vowel', 'vowel', 'vowel', 'vowel', 'vowel']})

    with_features = textgrid_df.merge(classes, on='phone', how='left')

    print(with_features[['phone', 'word', 'manner']].head())

.. code-block:: text

      phone    word manner
    0    sp      sp    NaN
    1    ay     I'm  vowel
    2     m     I'm  nasal
    3     t  twelve   stop
    4     w  twelve  glide


Getting the measurements
------------------------

Now read the formants back from the CSV file.
``interpolate_measures()`` finds the value of each measurement at each
of our times.

.. code-block:: python

    formants = pd.read_csv('im_twelve_formants.csv')

    vowels_df = phon.interpolate_measures(
        meas_df=formants[['sec', 'F1', 'F2', 'F3', 'F4']],  # the measurements
        meas_ts='sec',     # their time column
        interp_df=vowels_df,     # the table that we are adding them to
        interp_ts='obs_t', # the times at which we want them
        overwrite=True)

    print(vowels_df[['phone', 'obs_t', 'F1', 'F2', 'F3']].head(6).round(3))

.. code-block:: text

      phone     obs_t        F1        F2        F3
    1    ay  0.058633  1076.738  1557.308  2988.605
    1    ay  0.094011  1004.335  1748.363  2895.217
    1    ay  0.129389   915.301  1881.853  2788.057
    5    eh  0.433988   837.506  1613.278  2835.112
    5    eh   0.48656   698.415  1477.701  2971.429
    5    eh  0.539131   696.213  1429.007  3109.551


Checking the measurements
-------------------------

Always look at where your measurements came from.

.. code-block:: python

    ax, f, t, Sxx = phon.sgram(x, fs, tf=5000)
    for name, color in zip(['F1', 'F2', 'F3', 'F4'], ['red', 'blue', 'darkorange', 'magenta']):
        ax.plot(vowels_df.obs_t, vowels_df[name], 'o', color=color, label=name)
    ax.legend(loc='upper center')

.. image:: ../images/vignettes/tg_formants.png
   :alt: spectrogram with formants marked at three times in each vowel


Saving a TextGrid
-----------------

``df_to_tg()`` goes the other way, and writes dataframes as the tiers of
a new TextGrid.  ``tiercols`` names the label column of each dataframe.

.. code-block:: python

    phon.df_to_tg([word_df, phone_df], tiercols=['word', 'phone'],
                  outfile='im_twelve_copy.TextGrid')


Things to try
-------------

* Use ``add_context()`` to add the preceding and following *word*.
* Add the two preceding phones instead of one.
* Make a dataframe of just the consonants.
* Add a column that records whether each vowel is a diphthong.
* Plot only the word "twelve", with its phones.
