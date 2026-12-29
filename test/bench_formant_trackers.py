"""Accuracy and speed of the formant trackers on the VTR database (Deng et al., 2006), as
reported in the "Tracking formants" page of the documentation.

    python test/bench_formant_trackers.py VTR_DIR [--jobs J]

VTR_DIR is the `VTR_phonlab` directory of https://github.com/phonetics-projects/VTRFormants .
The best fixed setting of each tracker is chosen on every other file of the train set, and all
settings are scored on the test set.  FDR and FEE are defined as in Gowda et al. (2021), with
thresholds of 30% and 300 Hz, over the frames of vowels.  Frames where a tracker reports no
value count against FDR and are left out of FEE.
"""
import argparse
import glob
import os
import time
from collections import Counter
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import phonlab as phon

VOWELS = {"iy", "ih", "eh", "ey", "ae", "aa", "aw", "ay", "ah", "ao", "oy", "ow", "uh", "uw", "ux", "er", "ax",
          "ix", "axr", "ax-h"}
ALGORITHMS = ("IFC", "LPC", "RLPC", "TVLP", "DPPT")
ORDERS = (8, 10, 12, 14, 16, 18)
TVLP_ORDERS = (6, 8, 10, 12)    # TVLP_formants() analyzes a narrower band (tf=4000), with order 8 by default
DELTAFS = (950, 1000, 1050, 1100, 1150, 1200, 1250)


def calls(x, fs, parallel=False):
    """{(algorithm, setting): a function that runs it}; the setting 'auto' chooses its own."""
    def dppt_auto():
        deltaF = phon.choose_speaker(x, fs)[1]
        return phon.DPPT_formants(x, fs, deltaF=deltaF if np.isfinite(deltaF) else 1100)

    out = {("IFC", "auto"): lambda: phon.IFC_formants(x, fs, speaker=-1, parallel=parallel),
           ("LPC", "auto"): lambda: phon.LPC_formants(x, fs),
           ("RLPC", "auto"): lambda: phon.RLPC_formants(x, fs)[0],
           ("TVLP", "auto"): lambda: phon.TVLP_formants(x, fs),
           ("DPPT", "auto"): dppt_auto}
    for s in (0, 1, 2):
        out["IFC", s] = lambda s=s: phon.IFC_formants(x, fs, speaker=s, parallel=parallel)
    for o in ORDERS:
        out["LPC", o] = lambda o=o: phon.LPC_formants(x, fs, order=o)
        out["RLPC", o] = lambda o=o: phon.RLPC_formants(x, fs, order=o)[0]
    for o in TVLP_ORDERS:
        out["TVLP", o] = lambda o=o: phon.TVLP_formants(x, fs, order=o)
    for d in DELTAFS:
        out["DPPT", d] = lambda d=d: phon.DPPT_formants(x, fs, deltaF=d)
    return out


def score_file(wav):
    """Per setting, for F1-F3: vowel frames, detected, summed deviation, frames with a value."""
    warnings.simplefilter("ignore")
    x, fs = phon.loadsig(wav, chansel=[0])
    ref = pd.read_csv(wav[:-4] + ".csv")
    phones = phon.tg_to_df(wav[:-4] + ".TextGrid")[0]
    out = {}
    for name, fn in calls(x, fs).items():
        df = fn()
        t = df["sec"].to_numpy()
        mask = np.zeros(len(t), dtype=bool)
        for t1, t2, lab in zip(phones["t1"], phones["t2"], phones["phone"]):
            if lab in VOWELS:
                mask |= (t >= t1) & (t < t2)
        a = np.zeros((3, 4))
        for i, k in enumerate(("F1", "F2", "F3")):
            r = np.interp(t, ref["sec"], ref[k])[mask]
            f = df[k].to_numpy()[mask]
            dev = np.abs(f - r)
            ok = ~np.isnan(f)
            a[i] = mask.sum(), (ok & (dev / r < 0.3) & (dev < 300)).sum(), dev[ok].sum(), ok.sum()
        out[name] = a
    return out


def summarize(results, name):
    a = sum(r[name] for r in results)
    return 100 * a[:, 1] / a[:, 0], a[:, 2] / a[:, 3]


def show(results, name, label=""):
    fdr, fee = summarize(results, name)
    print(f"  {name[0]:5}{str(name[1]):>6}  FDR " + " ".join(f"{q:5.1f}" for q in fdr) + f"  mean {fdr.mean():5.1f}"
          "  FEE " + " ".join(f"{q:4.0f}" for q in fee) + label)


def best_setting(result, algorithm):
    """The fixed setting of `algorithm` that does best on one file: most formants detected, then least error."""
    fixed = [n for n in result if n[0] == algorithm and n[1] != "auto"]
    return max(fixed, key=lambda n: (result[n][:, 1].sum(), -(result[n][:, 2] / np.maximum(result[n][:, 3], 1)).sum()))


def best(results, files):
    """Scores when the best setting is picked for every file (it takes the reference formants to do that), and
    how often each setting was picked for women and for men.  DPPT's "best" is deltaF from choose_speaker()."""
    sexes = [w.split("/")[-2][0].lower() for w in files]
    for a in ALGORITHMS:
        picks = [(a, "auto") if a == "DPPT" else best_setting(r, a) for r in results]
        chosen = [{(a, "best"): r[n]} for r, n in zip(results, picks)]
        show(chosen, (a, "best"))
        for sex in "fm":
            subset = [c for c, s in zip(chosen, sexes) if s == sex]
            counts = Counter(n[1] for n, s in zip(picks, sexes) if s == sex)
            show(subset, (a, "best"), f"   {'women' if sex == 'f' else 'men'}, picks: {counts.most_common()}")
    for sex in "fm":
        deltaF = [phon.choose_speaker(*phon.loadsig(w, chansel=[0]))[1] for w, s in zip(files, sexes) if s == sex]
        print(f"  deltaF from choose_speaker(), {'women' if sex == 'f' else 'men'}: median {np.median(deltaF):.0f} Hz, "
              f"quartiles {np.percentile(deltaF, 25):.0f} to {np.percentile(deltaF, 75):.0f}")


def timing(files, settings, repeats=7):
    """ms of processing per second of audio, one file at a time, on the 5 files of median length."""
    audio = [phon.loadsig(w, chansel=[0]) for w in files]
    dur = np.array([len(x) / fs for x, fs in audio])
    typical = [audio[i] for i in np.argsort(np.abs(dur - np.median(dur)))[:5]]
    runs = [calls(x, fs, parallel=True) for x, fs in typical]
    for name in settings:
        runs[0][name]()    # compile and load before timing
    seconds = {name: [] for name in settings}
    for _ in range(repeats):
        for name in settings:
            start = time.perf_counter()
            for run in runs:
                run[name]()
            seconds[name].append(time.perf_counter() - start)
    total = sum(len(x) / fs for x, fs in typical)
    return {name: 1000 * np.median(v) / total for name, v in seconds.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vtr_dir")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    test = sorted(glob.glob(f"{args.vtr_dir}/test/*/*/*.wav"))
    dev = sorted(glob.glob(f"{args.vtr_dir}/train/*/*/*.wav"))[::2]
    # one thread per worker process, or the workers fight over the cores; restored for timing
    saved = dict(os.environ)
    os.environ.update(OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    with Pool(args.jobs) as pool:
        dev_results = pool.map(score_file, dev, chunksize=2)
        test_results = pool.map(score_file, test, chunksize=2)
    os.environ.clear()
    os.environ.update(saved)
    fixed_best = {a: max((n for n in dev_results[0] if n[0] == a and n[1] != "auto"),
                   key=lambda n: summarize(dev_results, n)[0].mean()) for a in ALGORITHMS}
    print(f"{len(test)} test files; * = best fixed setting, chosen on {len(dev)} train files")
    for name in test_results[0]:
        show(test_results, name, " *" if fixed_best[name[0]] == name else "")
    for sex in "fm":
        print(f"test files of {'women' if sex == 'f' else 'men'}")
        subset = [r for r, w in zip(test_results, test) if w.split("/")[-2][0].lower() == sex]
        for a in ALGORITHMS:
            show(subset, (a, "auto"))
            show(subset, fixed_best[a])
    print("best setting for each file")
    best(test_results, test)
    print("processing time, ms per second of audio")
    for name, ms in timing(test, [n for a in ALGORITHMS for n in ((a, "auto"), fixed_best[a])]).items():
        print(f"  {name[0]:5}{str(name[1]):>6}  {ms:6.1f}")
