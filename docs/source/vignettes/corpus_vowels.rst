Working with a Corpus: Vowels
=============================

The preceding vignettes illustrated some phonlab functions one
recording at a time.  This one is a complete example of a small corpus
study: we measure the vowel formants of 100 speakers of Mexican
Spanish, normalize for differences in vocal tract length, and compare
stressed and unstressed vowels.  The steps here are relevant to how
you could use phonlab in many projects.  One complication that we
faced with the Dimex corpus is that the annotations are not in
textgrid files; instead they are in plain text tables.  So the
illustration shows how to read such tables into annotation dataframes.

The steps that will be illustrated in this vignette are:

1. Work out how to read the annotation files.
2. Measure **one** recording, and check the result.
3. Put those steps into a callable python function.
4. Run the function on every recording, and collect the results in one table.
5. Check, normalize and plot the measurements.

After collecting the measurements into a dataframe, we can write that
to a .csv file that can be ported to R for statistical analysis and
making figures, if that is your preferred method, but we also
illustrate here how to make plots in python.
   
The corpus
----------

The recordings are from the DIMEx100 corpus of Mexican Spanish (Pineda
et al., 2004, 2010), which you can request from its authors.  Each
speaker read a set of sentences and the file names contain a speaker
id and a sentence number (``s00801.wav``: speaker ``s008``, sentence
``01``). Each recording is also paired with annotation files for
phones (``s00801_phn.txt``) and words (``s00801_wrd.txt``). 

The files for one recording, ``s00801``, are in the ``phonlab`` repository
(in `phonlab/data/example_audio/dimex
<https://github.com/phonetics-projects/phonlab/tree/master/phonlab/data/example_audio/dimex>`_).
If you download them into your ``dimex`` folder, you can follow the first two
sections without the rest of the corpus.

You will need two packages in addition to ``phonlab``: ``seaborn``, for the
plots, and ``fileorganize``, to make a list of the files in the corpus (with
conda or uv, see :doc:`/getting_started`).

.. code-block:: bash

    pip install seaborn fileorganize

.. code-block:: python

    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import phonlab as phon

    corpus = Path('dimex')   # change this to where your copy is

Reading the labels
------------------

Many corpora do not use Praat TextGrids and for these we will need to work out how to read the annotation files.  The DIMEx100 annotation files are plain
text, with two lines of header and then each subsequent line has the (1) start time, (2) end time and (3) label of
each interval.  Times are in milliseconds.

.. code-block:: none

    MillisecondsPerFrame: 1.0
    END OF HEADER
    0.000000 59.491978 .sil
    59.491978 91.577538 p_c
    91.577538 105.614975 p
    105.614975 170.454544 e_7

``pandas.read_csv()`` can read this.  We write a function that returns the
same kind of dataframe that :func:`phonlab.tg_to_df` makes from a TextGrid,
with columns ``t1``, ``t2`` and one for the labels, with times in seconds.

.. code-block:: python

    def read_annotation(path, tier):
        df = pd.read_csv(path, sep=r'\s+', skiprows=2, names=['t1', 't2', tier])
        df[['t1', 't2']] /= 1000   # milliseconds to seconds
        return df

    phone_df = read_annotation(corpus / 's00801_phn.txt', 'phone')
    word_df = read_annotation(corpus / 's00801_wrd.txt', 'word')
    print(phone_df.head(8))

.. code-block:: text

             t1        t2 phone
    0  0.000000  0.059492  .sil
    1  0.059492  0.091578   p_c
    2  0.091578  0.105615     p
    3  0.105615  0.170455   e_7
    4  0.170455  0.230615    r(
    5  0.230615  0.291444     o
    6  0.291444  0.372995     n
    7  0.372995  0.451872     o

In the phone labels ``_7`` marks a stressed vowel (``e_7`` is a stressed /e/),
and ``_c`` marks the closure of a stop.

Once the labels are in dataframes, everything in :doc:`textgrids` applies.
Here we plot the first 1.18 seconds with its labels.  Always look at some data
before you process hundreds of files.

.. code-block:: python

    x, fs = phon.loadsig(corpus / 's00801.wav', chansel=[0])

    end = 1.18   # just after the third word
    fig, [words_ax, phones_ax, spec_ax] = phon.make_figure([1, 1, 6])
    phon.plot_tier(word_df, 0, end, ax=words_ax, fontsize=18)
    phon.plot_tier(phone_df, 0, end, ax=phones_ax, fontsize=16,
                   mark_in_plot=[spec_ax])
    phon.sgram(x[:int(end * fs)], fs, ax=spec_ax, cmap='Greys')

.. image:: ../images/vignettes/dimex_labels.png
    :width: 100%

Measuring the vowels in one recording
-------------------------------------

First we track the formants through the whole recording with
:func:`phonlab.IFC_formants`.  Its ``speaker`` argument tells the tracker about
how long a vocal tract to expect: 0 for long, 1 for medium.  This speaker is a
woman, so for now we set it to 1 by hand.  When we process the whole corpus,
``phonlab`` will choose it for us.

.. code-block:: python

    formants_df = phon.IFC_formants(x, fs, speaker=1)
    print(formants_df.head())

.. code-block:: text

        sec       F1        F2        F3        F4
    0  0.01  435.156  2319.191  2983.358  4097.534
    1  0.02  200.000  2186.234  3009.676  4135.804
    2  0.03  362.462  2080.944  3027.962  4138.987
    3  0.04  200.000  1943.848  3044.462  4119.730
    4  0.05  200.000  1954.227  3010.357  4223.443

Next we make a table with one row for each vowel.  ``add_context()`` records
the phones before and after each one, ``merge_tiers()`` finds the word that
each is in, and then we keep only the vowels.  ``explode_intervals()`` adds the
time at which to take the measurement (here the midpoint, 0.5 of the way
through the vowel), and ``interpolate_measures()`` looks up the formants at
that time.

.. code-block:: python

    VOWELS = ['i', 'e', 'a', 'o', 'u']

    phone_df = phon.add_context(phone_df, 'phone', nprev=1, nnext=1)
    merged_df = phon.merge_tiers(phone_df, word_df, suffixes=['', '_word'])

    # 'e_7' becomes the vowel 'e', with stress recorded in its own column
    merged_df['stress'] = merged_df.phone.str.endswith('_7').map(
        {True: 'stressed', False: 'unstressed'})
    merged_df['phone'] = merged_df.phone.str.removesuffix('_7')

    vowels_df = merged_df[merged_df.phone.isin(VOWELS)]
    vowels_df = phon.explode_intervals([0.5], ts=['t1', 't2'], df=vowels_df)
    vowels_df = phon.interpolate_measures(
        meas_df=formants_df, meas_ts='sec',
        interp_df=vowels_df, interp_ts='obs_t', overwrite=True)

    print(vowels_df[['prev_phone1', 'phone', 'next_phone1', 'word',
                     'stress', 'obs_t', 'F1', 'F2']].head(8).round(3).to_string())

.. code-block:: text

       prev_phone1 phone next_phone1       word      stress     obs_t       F1        F2
    3            p     e          r(       pero    stressed  0.138035  351.245  2111.880
    5           r(     o           n       pero  unstressed  0.261029  366.399  1449.990
    7            n     o           s         no  unstressed  0.412433  416.466  1432.088
    9            s     o          -R     so_7lo    stressed  0.590575  626.948  1695.165
    12           l     o           a     so_7lo  unstressed  0.723262  432.306  1417.824
    13           o     a           m  ame_7rica  unstressed  0.779412  423.210  1413.186
    15           m     e          r(  ame_7rica  unstressed  0.908422  200.000  2218.250
    17          r(     i         k_c  ame_7rica    stressed  1.010027  431.661  2649.989

Look at these numbers.  An F1 of exactly 200 Hz for /e/ is not believable:
200 Hz is the lowest value that the tracker will report, so this is a tracking
error.  We will deal with such cases once we have all of the data.

A function for one file
-----------------------

Now we collect those steps into a function, so that we can run them on any
recording.  It takes the folder, the file name without ``.wav``, and the
``speaker`` setting for the formant tracker.  ``tol`` is the farthest that a
measurement time may be from the nearest formant frame.  The frames are 10 ms
apart, so we allow a little more than half of that.

.. code-block:: python

    def measure_vowels(folder, name, ifc_speaker):
        x, fs = phon.loadsig(folder / f'{name}.wav', chansel=[0])
        formants_df = phon.IFC_formants(x, fs, speaker=ifc_speaker)
        # at this point you could use formants_df.to_csv() to save the IFC results

        phone_df = read_annotation(folder / f'{name}_phn.txt', 'phone')
        word_df = read_annotation(folder / f'{name}_wrd.txt', 'word')
        phone_df = phon.add_context(phone_df, 'phone', nprev=1, nnext=1)
        merged_df = phon.merge_tiers(phone_df, word_df, suffixes=['', '_word'])

        merged_df['stress'] = merged_df.phone.str.endswith('_7').map(
            {True: 'stressed', False: 'unstressed'})
        merged_df['phone'] = merged_df.phone.str.removesuffix('_7')
        merged_df['duration'] = merged_df.t2 - merged_df.t1

        vowels_df = merged_df[merged_df.phone.isin(VOWELS)]
        vowels_df = phon.explode_intervals([0.5], ts=['t1', 't2'], df=vowels_df)
        return phon.interpolate_measures(
            meas_df=formants_df, meas_ts='sec',
            interp_df=vowels_df, interp_ts='obs_t', overwrite=True,
            tol=0.006)

    print(len(measure_vowels(corpus, 's00801', 1)), 'vowels')

.. code-block:: text

    17 vowels

The whole corpus
----------------

The rest of the vignette needs the corpus.  ``dir_to_df()`` from the
``fileorganize`` package finds every file that matches a pattern, and the named
groups in the pattern (``subj`` and ``sentence``) become columns.  The ``$``
at the end of the pattern means that the name must end in ``.wav``, which
leaves out backup files such as ``s08103.wav.old``.

.. code-block:: python

    from fileorganize import dir_to_df

    files_df = dir_to_df(corpus,
                         fnpat=r'(?P<subj>s\d\d\d)(?P<sentence>\d\d)\.wav$',
                         addcols=['barename'])

That is every recording of all 100 speakers.  If you have information about the
talkers, such as age or gender, in a spreadsheet, this is a good place to read
it and ``merge()`` it with the list of files.

.. code-block:: python

    files_df = files_df.sort_values(['subj', 'sentence'])
    print(len(files_df), 'recordings from', files_df.subj.nunique(), 'speakers')
    print(files_df[['fname', 'barename', 'subj', 'sentence']].head())

.. code-block:: text

    500 recordings from 100 speakers
            fname barename  subj sentence
    0  s00101.wav   s00101  s001       01
    1  s00102.wav   s00102  s001       02
    2  s00103.wav   s00103  s001       03
    3  s00104.wav   s00104  s001       04
    4  s00105.wav   s00105  s001       05

Choosing the ``speaker`` setting
********************************

:func:`phonlab.choose_speaker` picks the ``speaker`` setting for us,
by estimating the length of the talker's vocal tract from a sample of
speech.  (``IFC_formants(speaker=-1)`` calls it on the audio that it
is given.)  It aims for about 5 seconds of speech, and most of these
recordings are shorter than that.  From ``s00801`` alone it would
choose 0, but from each of the other four recordings by the same woman
it chooses 1.  So we join each talker's recordings together, choose
once with the function ``choose_speaker()``, and use that setting for
all of the recordings from that talker.  Note that you don't have to
concatenate every utterance produced by a talker in your corpus, just
enough to get the 5 seconds of voiced speech that is needed.  Also
note that the loop here assumes that all of the files that are being
concatenated have the same sampling frequency ``fs`` which is a
reasonable assumption but which if it is wrong could result in an
error.

This loop reads every recording.  On a laptop with an Apple M1 Pro processor it
takes about 50 seconds, which is longer than the measurement loop below.

.. code-block:: python

    ifc_speaker = {}
    for subj, talker_files in files_df.groupby('subj'):
        audio = []
        for row in talker_files.itertuples():
            x, fs = phon.loadsig(corpus / row.relpath / row.fname, chansel=[0])
            audio.append(x)
        speaker, deltaF = phon.choose_speaker(np.concatenate(audio), fs)
        ifc_speaker[subj] = speaker

    files_df['ifc_speaker'] = files_df.subj.map(ifc_speaker)

    choices = pd.Series(ifc_speaker)
    print(choices.head())            # the first few speakers
    print(choices.value_counts())    # how many got each setting

``choose_speaker()`` said to use speaker=0 for 58 of the talkers and
speaker=1 for the other 42.

.. code-block:: text

    s001    0
    s002    0
    s003    0
    s004    0
    s005    0
    dtype: int64
    0    58
    1    42
    Name: count, dtype: int64

Measuring every file
********************

Now we loop over the files, measure each one, add the information about the
talker, and stack the results with ``pd.concat()``.  For the 500 recordings in
this corpus the loop takes about 40 seconds on the same laptop.

.. code-block:: python

    results = []
    for row in files_df.itertuples():
        df = measure_vowels(corpus / row.relpath, row.barename, row.ifc_speaker)
        df['speaker'] = row.subj
        df['sentence'] = row.sentence
        results.append(df)

    data_df = pd.concat(results, ignore_index=True)
    data_df.to_csv('dimex_vowels.csv', index=False)  # save the table for the future
    print(len(data_df), 'vowels from', len(files_df), 'recordings')

.. code-block:: text

    10577 vowels from 500 recordings

Saving the table means that you can do the analysis below, now or in another
program, without measuring everything again.

Checking the measurements
-------------------------

Automatic measurements always include some errors.  Here we can find one kind
easily: vowels where F1 is at the tracker's 200 Hz limit.  We remove them.

.. code-block:: python

    at_floor = data_df.F1 <= 200
    print(at_floor.sum(), 'of', len(data_df), 'vowels removed')
    data_df = data_df[~at_floor]

.. code-block:: text

    140 of 10577 vowels removed

Then count what you have.

.. code-block:: python

    print(pd.crosstab(data_df.stress, data_df.phone, margins=True))

.. code-block:: text

    phone          a     e     i     o    u    All
    stress                                        
    stressed     923   826   365   534  164   2812
    unstressed  2007  2535   944  1778  361   7625
    All         2930  3361  1309  2312  525  10437

Then see whether the typical values make sense.  For each speaker F1 should be
highest for /a/, and F2 should be highest for /i/.  With 100 speakers we do not
want to read through all of the values, so we compute the median for each
speaker and vowel, and ask for any exceptions.

.. code-block:: python

    F1 = data_df.pivot_table(index='speaker', columns='phone', values='F1',
                             aggfunc='median')
    F2 = data_df.pivot_table(index='speaker', columns='phone', values='F2',
                             aggfunc='median')
    print(F1.head().round())
    print(F2.head().round())
    print('F1 not highest for /a/:', list(F1.index[F1.idxmax(axis=1) != 'a']))
    print('F2 not highest for /i/:', list(F2.index[F2.idxmax(axis=1) != 'i']))

.. code-block:: text

    phone        a      e      i      o      u
    speaker                                   
    s001     541.0  439.0  307.0  385.0  331.0
    s002     619.0  435.0  292.0  461.0  308.0
    s003     589.0  420.0  238.0  434.0  271.0
    s004     565.0  413.0  264.0  453.0  363.0
    s005     515.0  397.0  264.0  428.0  274.0
    phone         a       e       i       o       u
    speaker                                        
    s001     1572.0  1753.0  2171.0  1239.0  1153.0
    s002     1540.0  1862.0  2334.0  1257.0  1142.0
    s003     1494.0  1768.0  2160.0  1335.0  1304.0
    s004     1436.0  1756.0  2046.0  1279.0  1217.0
    s005     1480.0  1683.0  2092.0  1096.0  1143.0
    F1 not highest for /a/: ['s028', 's043']
    F2 not highest for /i/: ['s041']

Any speaker listed here deserves a closer look, at their labels and their
formant tracks.  We may want to try a different 'speaker' parameter for these.

Vocal tract length normalization
--------------------------------

Speakers with shorter vocal tracts have higher formant frequencies, for the
same vowel.  :func:`phonlab.deltaF_norm` estimates a vocal tract length scale factor, ∆F, for
each speaker from all of their vowels, and divides the formants by it
(Johnson, 2020).

.. code-block:: python

    norm_df = phon.deltaF_norm(data_df, column='speaker')
    deltaF = norm_df.groupby('speaker').deltaF.first()
    print(deltaF.head().round())
    print(deltaF.describe().round())

.. code-block:: text

    speaker
    s001     988.0
    s002    1022.0
    s003     992.0
    s004     971.0
    s005     951.0
    Name: deltaF, dtype: float64
    count     100.0
    mean     1051.0
    std       100.0
    min       897.0
    25%       968.0
    50%      1006.0
    75%      1152.0
    max      1247.0
    Name: deltaF, dtype: float64

Now we can compare the vowel spaces before and after normalization.  Each
contour outlines the densest part of a vowel category.  The axes are reversed
so that the plot is arranged like the conventional vowel space, with high vowels at the top
and front vowels at the left.

.. code-block:: python

    sns.set_theme()
    levels = [0.5, 0.9]   # outline the densest 50% and 10% of each vowel

    fig, [raw_ax, norm_ax] = plt.subplots(ncols=2, figsize=(9, 4))
    sns.kdeplot(norm_df, x='F2', y='F1', hue='phone', hue_order=VOWELS,
                common_norm=False, levels=levels, legend=False, ax=raw_ax)
    raw_ax.set(title='Raw (Hz)', xlim=(2900, 600), ylim=(950, 100))

    sns.kdeplot(norm_df, x='F2/∆F', y='F1/∆F', hue='phone', hue_order=VOWELS,
                common_norm=False, levels=levels, ax=norm_ax)
    norm_ax.set(title='Normalized', xlim=(2.6, 0.7), ylim=(0.85, 0.1))
    sns.move_legend(norm_ax, 'upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()

.. image:: ../images/vignettes/dimex_normalization.png
    :width: 100%

Normalization removes differences between speakers that come from their vocal tract length,
and as a result the vowel categories overlap less.

Stressed and unstressed vowels
------------------------------

Finally, a research question: are unstressed vowels produced differently from
stressed ones?

.. code-block:: python

    fig, axes = plt.subplots(ncols=2, figsize=(9, 4))
    for ax, stress in zip(axes, ['stressed', 'unstressed']):
        sns.kdeplot(norm_df[norm_df.stress == stress], x='F2/∆F', y='F1/∆F',
                    hue='phone', hue_order=VOWELS, common_norm=False,
                    levels=levels, legend=(stress == 'unstressed'), ax=ax)
        ax.set(title=stress.capitalize(), xlim=(2.6, 0.7), ylim=(0.85, 0.1))

        # write each vowel's symbol at its median F1 and F2
        medians = norm_df[norm_df.stress == stress].groupby('phone')[['F1/∆F', 'F2/∆F']].median()
        for vowel, row in medians.iterrows():
            ax.text(row['F2/∆F'], row['F1/∆F'], vowel, ha='center', va='center',
                    fontsize=16, fontweight='bold')
    sns.move_legend(axes[1], 'upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()

.. image:: ../images/vignettes/dimex_stress.png
    :width: 100%

The plot shows the median location of the vowels in the normalized
vowel space and putting these numbers in a table helps us see the
differences between stressed and unstressed vowels. This table has the
median normalized formants and duration (in seconds) for each vowel.

.. code-block:: python

    summary = norm_df.pivot_table(index='phone', columns='stress',
                                  values=['F1/∆F', 'F2/∆F', 'duration'],
                                  aggfunc='median')
    print(summary.round(2).to_string())

.. code-block:: text

              F1/∆F               F2/∆F            duration           
    stress stressed unstressed stressed unstressed stressed unstressed
    phone                                                             
    a          0.63       0.56     1.56       1.56     0.08       0.07
    e          0.43       0.42     1.86       1.79     0.07       0.06
    i          0.28       0.29     2.19       2.12     0.08       0.06
    o          0.45       0.43     1.24       1.22     0.07       0.06
    u          0.34       0.33     1.07       1.19     0.07       0.05

Unstressed vowels are shorter.  Unstressed /i/ and /e/ have a lower F2, and
unstressed /u/ a higher one, so all three are closer to the middle of the vowel
space.  Unstressed /a/ has a lower F1, which also brings it toward the middle.

This is a descriptive look with no statistical modeling.  The stressed and unstressed
vowels come from different words and phonetic contexts, which the
``prev_phone1``, ``next_phone1`` and ``word`` columns would let you examine.

Things to try
-------------

- Test the effect of stress with a mixed-effects model, with speaker and word
  as random effects.
- Take measurements at several points in each vowel, for example
  ``explode_intervals([0.2, 0.5, 0.8], ...)``, and look at how the formants
  change.
- Use ``next_phone1`` to see how a following consonant affects F2.
- Write a TextGrid for each recording with :func:`phonlab.df_to_tg`, so that
  you can look at the labels in Praat.
- Track the formants with :func:`phonlab.LPC_formants` instead, and compare the
  results.
- Save the formant tracks for each file, so that
  you can change the measurement points or selectively recompute
  formants without tracking all of the formants again.

References
----------

Johnson, K. (2020). The ∆F method of vocal tract length normalization for
vowels. *Laboratory Phonology*, 11(1), 10.
https://doi.org/10.5334/labphon.196

Pineda, L. A., Villaseñor Pineda, L., Cuétara, J., Castellanos, H., & López, I.
(2004). DIMEx100: A new phonetic and speech corpus for Mexican Spanish. In
*Advances in Artificial Intelligence – IBERAMIA 2004* (pp. 974–983).
Springer.

Pineda, L. A., Castellanos, H., Cuétara, J., Galescu, L., Juárez, J.,
Llisterri, J., Pérez, P., & Villaseñor, L. (2010). The Corpus DIMEx100:
Transcription and evaluation. *Language Resources and Evaluation*, 44(4),
347–370.
