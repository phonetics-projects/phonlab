Working with a Corpus: Fricatives
=================================

This vignette continues with the DIMEx100 corpus of Mexican Spanish, but uses
a different measurement strategy from the one in :doc:`corpus_vowels`.  There
we tracked formants at every moment of each recording, and then looked up the
values at the times we wanted.  Here we first find the times of interest, and
then take measurements only at those times.

The steps are:

1. Find the fricatives in the annotation files.
2. Measure the fricatives in **one** recording, and look at their spectra.
3. Put those steps into a function.
4. Run the function on every recording, and collect the results in one table.
5. Compare the four fricatives, and see how well the measurements tell them
   apart.

The corpus and packages
-----------------------

See :doc:`corpus_vowels` for a description of the corpus and its files.  In
addition to ``phonlab`` you will need ``seaborn`` for the plots,
``fileorganize`` to list the files, and ``scikit-learn`` for the classifier at
the end (with conda or uv, see :doc:`/getting_started`).

.. code-block:: bash

    pip install seaborn fileorganize scikit-learn

.. code-block:: python

    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import phonlab as phon

    corpus = Path('dimex')   # change this to where your copy is

Finding the fricatives
----------------------

We use the same function as before to read an annotation file, and then keep
the rows that are labeled with a fricative.  We will use four
of the corpus's fricative labels: ``f``, ``s``, ``x`` and ``Z``
(which we rewrite in IPA as ʒ).  Very short intervals don't give us much to
measure, so we keep those longer than 40 ms.

.. code-block:: python

    def read_annotation(path, tier):
        df = pd.read_csv(path, sep=r'\s+', skiprows=2, names=['t1', 't2', tier])
        df[['t1', 't2']] /= 1000   # milliseconds to seconds
        return df

    FRICATIVES = {'f': 'f', 's': 's', 'Z': 'ʒ', 'x': 'x'}   # corpus label: IPA

    def find_fricatives(path, min_dur=0.04):
        phone_df = read_annotation(path, 'phone')
        phone_df = phon.add_context(phone_df, 'phone', nprev=1, nnext=1)
        df = phone_df[phone_df.phone.isin(list(FRICATIVES))].copy()
        df['phone'] = df.phone.map(FRICATIVES)
        df['duration'] = df.t2 - df.t1
        df['time'] = (df.t1 + df.t2) / 2   # the midpoint, where we will measure
        return df[df.duration > min_dur]

    fric_df = find_fricatives(corpus / 's00801_phn.txt')
    print(fric_df[['phone', 'time', 'duration', 'prev_phone1', 'next_phone1']]
          .round(3).to_string(index=False))

.. code-block:: text

    phone  time  duration prev_phone1 next_phone1
        s 0.505     0.107           o         o_7
        s 1.723     0.070           e         t_c
        s 2.223     0.113         i_7           i
        s 2.499     0.297           i        .sil

Measuring one recording
-----------------------

Before measuring, we prepare the audio with :func:`phonlab.prep_audio`.  The
recordings were sampled at 44.1 kHz.  Sibilants have a lot of energy at high
frequencies, so we resample to 32 kHz, which keeps everything up to 16 kHz.
Pre-emphasis (``preemph``) boosts the high frequencies to offset the usual
downward tilt of the speech spectrum.

:func:`phonlab.fricative` then takes a 20 ms window centered on the time we
give it, computes a multitaper spectrum, and returns the measurements together
with the spectrum itself (``spec`` and ``freq``).

.. code-block:: python

    x, fs = phon.loadsig(corpus / 's00801.wav', chansel=[0])
    y, fs_y = phon.prep_audio(x, fs, target_fs=32000, preemph=0.94)

    fig, axes = plt.subplots(ncols=len(fric_df), figsize=(3 * len(fric_df), 3),
                             sharey=True, squeeze=False)
    for ax, row in zip(axes[0], fric_df.itertuples()):
        result = phon.fricative(y, fs_y, row.time)
        ax.plot(result.freq / 1000, result.spec)
        ax.axvline(result.Fm / 1000, color='green')
        ax.axvline(result.COG / 1000, color='red', linestyle='dashed')
        ax.set(title=f'[{row.phone}] at {row.time:.2f} s', xlabel='kHz')
    axes[0][0].set_ylabel('dB')
    fig.tight_layout()

.. image:: ../images/vignettes/dimex_fric_one.png
    :width: 100%

All of the fricatives in this sentence happen to be [s].  The solid green line
marks ``Fm``, the frequency of the main peak.  This is the *lowest* prominent
peak in the spectrum, which is not necessarily the highest one.  The dashed red
line marks ``COG``, the center of gravity of the spectrum.

The measurements fall into two families:

* **Peak measures** (Shadle, 2023; Shadle et al., 2023): ``Fm``, its amplitude
  ``Am``, and ``AmpD``, the difference between the peak and the lowest point of
  the spectrum below it.  ``AmpD`` tends to be large for sibilants.
* **Spectral moments** (Forrest et al., 1988): ``COG``, ``SD``, ``Skew`` and
  ``Kurtosis``, which summarize the shape of the whole spectrum.

A function for one file
-----------------------

This function measures all of the fricatives in one recording.  It returns the
table of measurements, and also the spectra, which we will average later.  The
``mode`` column records which settings ``fricative()`` used to find the main
peak.

.. code-block:: python

    MEASURES = ['Fm', 'Am', 'AmpD', 'mode', 'COG', 'SD', 'Skew', 'Kurtosis']

    def measure_fricatives(folder, name):
        df = find_fricatives(folder / f'{name}_phn.txt')
        x, fs = phon.loadsig(folder / f'{name}.wav', chansel=[0])
        y, fs_y = phon.prep_audio(x, fs, target_fs=32000, preemph=0.94)

        rows, spectra = [], []
        for time in df.time:
            result = phon.fricative(y, fs_y, time)
            rows.append([getattr(result, m) for m in MEASURES])
            spectra.append(result.spec)

        measures_df = pd.DataFrame(rows, columns=MEASURES, index=df.index)
        df = pd.concat([df, measures_df], axis=1)
        df['filename'] = name
        df['speaker'] = name[:4]
        return df, spectra

The whole corpus
----------------

``dir_to_df()`` lists the files, and a loop measures each one.  For the 500
recordings in this corpus the loop takes about 11 seconds on a laptop with an
Apple M1 Pro processor.  That is much quicker than tracking formants in the
same files, because we only analyze the moments that we are interested in.

.. code-block:: python

    from fileorganize import dir_to_df

    files_df = dir_to_df(corpus, fnpat=r'(?P<subj>s\d\d\d)(?P<sentence>\d\d)\.wav$',
                         addcols=['barename'])
    files_df = files_df.sort_values('barename', ignore_index=True)

    results, spectra = [], []
    for name in files_df.barename:
        df, specs = measure_fricatives(corpus, name)
        results.append(df)
        spectra.extend(specs)

    # infer_objects() makes the measurement columns numeric again: files with no
    # fricatives contribute empty columns that have no numeric type
    data_df = pd.concat(results, ignore_index=True).infer_objects()
    spectra = np.array(spectra)          # one row for each row of data_df
    data_df.to_csv('dimex_fricatives.csv', index=False)

    print(len(data_df), 'fricatives from', data_df.speaker.nunique(), 'speakers')
    print(data_df.phone.value_counts())

.. code-block:: text

    2959 fricatives from 100 speakers
    phone
    s    2479
    f     203
    x     200
    ʒ      77
    Name: count, dtype: int64

The corpus is far from balanced: [s] is much more common than the other three.
Keep that in mind when you look at plots and statistics.

.. code-block:: python

    print(data_df[['speaker', 'phone', 'Fm', 'AmpD', 'COG', 'SD']].head().round(1))

.. code-block:: text

    speaker phone      Fm  AmpD     COG      SD
    0    s001     s  1554.7  35.2  5978.2  2743.4
    1    s001     s  1750.0  40.9  6377.2  2680.1
    2    s001     x  3453.1  30.3  6393.7  2837.8
    3    s001     s  3632.8  41.0  6322.7  2755.5
    4    s001     x  3398.4  29.8  5711.2  2959.1

It is worth checking how often the main peak was hard to find.  The first
``mode`` is the strictest (a peak that stands out by 8 dB); the others are
progressively more lenient.

.. code-block:: python

    print(data_df['mode'].value_counts())

.. code-block:: text

    mode
    500/50%/8dB    2955
    500/33%/3dB       3
    500/50%/4dB       1
    Name: count, dtype: int64

Comparing the fricatives
------------------------

Averaging the spectra of all the tokens of each fricative shows the typical
shape of each one.  All of the spectra share the same frequency scale, which we
take from the last result of ``fricative()``.

.. code-block:: python

    PHONES = ['f', 's', 'ʒ', 'x']
    freq = phon.fricative(y, fs_y, fric_df.time.iloc[0]).freq

    fig, ax = plt.subplots(figsize=(8, 4))
    for phone in PHONES:
        mean_spec = spectra[data_df.phone == phone].mean(axis=0)
        ax.plot(freq / 1000, mean_spec, label=phone)
    ax.set(xlabel='Frequency (kHz)', ylabel='Amplitude (dB)')
    ax.legend();

.. image:: ../images/vignettes/dimex_fric_spectra.png
    :width: 100%

We can also plot the fricatives as a "space", in the way that we plot vowels in
an F1 by F2 space.  Here are two candidates: one made from peak measures and
one from moments.

.. code-block:: python

    fig, axes = plt.subplots(ncols=2, figsize=(9, 4))
    for ax, (xvar, yvar) in zip(axes, [('AmpD', 'Fm'), ('SD', 'COG')]):
        sns.kdeplot(data_df, x=xvar, y=yvar, hue='phone', hue_order=PHONES,
                    common_norm=False, levels=[0.5, 0.8], legend=(yvar == 'COG'),
                    ax=ax)
    axes[0].set(xlim=(0, 65), ylim=(0, 15000))
    axes[1].invert_xaxis()   # reverse the SD axis
    sns.move_legend(axes[1], 'upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()

.. image:: ../images/vignettes/dimex_fric_spaces.png
    :width: 100%

.. code-block:: python

    summary = data_df.groupby('phone')[['Fm', 'AmpD', 'COG', 'SD', 'Skew',
                                        'Kurtosis', 'duration']].median()
    # reset_index() puts 'phone' on the same header row as the other columns
    print(summary.loc[PHONES].round(2).reset_index().to_string(index=False))

.. code-block:: text

    phone      Fm  AmpD     COG      SD  Skew  Kurtosis  duration
        f 6796.88 30.95 6664.04 2899.08 -0.39     -0.97      0.09
        s 5976.56 43.05 6860.40 2622.97 -0.39     -0.67      0.08
        ʒ 3093.75 26.39 5649.85 3002.51 -0.01     -1.04      0.08
        x 2429.69 23.77 6207.39 2964.13 -0.14     -1.11      0.09

[s] stands out from the others: its average spectrum has the most energy from 4
to 14 kHz, it has the largest ``AmpD``, and the smallest ``SD``.  [x] and [ʒ]
have the lowest main peaks, which is what we expect when there is a longer
cavity in front of the constriction.  The average spectrum of [ʒ] also has a
strong peak near 300 Hz, from voicing.  [f] has no resonating cavity to speak
of, so its spectrum is fairly flat, and ``Fm`` falls in one of two quite
different regions (the two islands in the plot of ``Fm`` by ``AmpD``).  Notice
that ``Skew`` and ``Kurtosis`` differ only a little among the fricatives.

How well do the measurements separate the fricatives?
-----------------------------------------------------

One way to compare sets of measurements is to train a classifier, here a linear
discriminant analysis (LDA), to guess which fricative each token is.  Two
choices make the test fair:

* **Held-out speakers.**  The classifier is tested on speakers that it did not
  see in training (``StratifiedGroupKFold``).
* **Equal weight for each fricative.**  Because [s] is so common, a classifier
  could score well by usually guessing [s].  We set equal ``priors``, and score
  with "balanced accuracy", the average of the proportion correct for each of
  the four fricatives.  Guessing would score 0.25.

.. code-block:: python

    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                         cross_val_score)

    lda = LinearDiscriminantAnalysis(priors=[0.25] * 4)
    folds = StratifiedGroupKFold(n_splits=5)
    sets = {'peaks': ['Fm', 'Am', 'AmpD', 'duration'],
            'moments': ['COG', 'SD', 'Skew', 'Kurtosis', 'duration'],
            'both': ['Fm', 'Am', 'AmpD', 'COG', 'SD', 'Skew', 'Kurtosis', 'duration']}

    for label, columns in sets.items():
        scores = cross_val_score(lda, data_df[columns], data_df.phone, cv=folds,
                                 groups=data_df.speaker, scoring='balanced_accuracy')
        print(f'{label:8s} {scores.mean():.2f} (sd {scores.std():.2f})')

.. code-block:: text

    peaks    0.65 (sd 0.04)
    moments  0.66 (sd 0.02)
    both     0.72 (sd 0.03)

A confusion table shows which fricatives are mistaken for each other.  Each row
is the fricative that was said, and gives the proportion of its tokens that
were classified as each of the four.

.. code-block:: python

    guess = cross_val_predict(lda, data_df[sets['both']], data_df.phone,
                              cv=folds, groups=data_df.speaker)
    confusion = pd.crosstab(data_df.phone, guess, rownames=['said'],
                            colnames=['guessed'], normalize='index')
    print(confusion.loc[PHONES, PHONES].round(2))

.. code-block:: text

    guessed     f     s     ʒ     x
    said                           
    f        0.73  0.04  0.04  0.19
    s        0.06  0.89  0.01  0.04
    ʒ        0.14  0.04  0.65  0.17
    x        0.08  0.20  0.11  0.61

Peak measures and moments do about equally well on their own, and using both is
better than either, so they carry somewhat different information.  [s] is
identified most reliably (0.89).  The most common confusions are [x] guessed as
[s] (0.20), [f] guessed as [x] (0.19), and [ʒ] guessed as [x] (0.17).  The
accuracy here is a lower limit on how different these fricatives are:  we
measured a single 20 ms window at the midpoint, and listeners also use the
transitions into the neighboring vowels.

Things to try
-------------

- Use ``next_phone1`` to see how a following vowel, such as a rounded one,
  affects ``COG`` or ``Fm``.
- Measure at several points in each fricative, for example a quarter, half and
  three quarters of the way through.
- Try :func:`phonlab.tandem_fric`, which averages spectra over 40 ms to give a
  more stable estimate.
- Change ``target_fs`` to 16000.  Which measurements change the most?
- The labels ``tS`` and ``D`` also involve frication.  Where would you take
  measurements for those?

References
----------

Forrest, K., Weismer, G., Milenkovic, P. and Dougall, R.N. (1988) Statistical
analysis of word-initial voiceless obstruents: Preliminary data. *J. Acoust.
Soc. Am.*, 84(1), 115–123.

Pineda, L. A., Villaseñor Pineda, L., Cuétara, J., Castellanos, H., & López, I.
(2004). DIMEx100: A new phonetic and speech corpus for Mexican Spanish. In
*Advances in Artificial Intelligence – IBERAMIA 2004* (pp. 974–983).
Springer.

Shadle, C. (2023) Alternatives to moments for characterizing fricatives:
Reconsidering Forrest et al. (1988). *J. Acoust. Soc. Am.*, 153(2), 1412–1426.
https://doi.org/10.1121/10.0017231

Shadle, C., Chen, W-R., Koenig, L.L. and Preston, J.L. (2023) Refining and
extending measures for fricative spectra, with special attention to the
high-frequency range. *J. Acoust. Soc. Am.*, 154(3), 1932–1944.
https://doi.org/10.1121/10.0021075
