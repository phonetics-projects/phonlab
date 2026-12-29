"""Benchmark the constants in gci() against EGG closing instants.

    python test/bench_gci_constants.py CORPUS [--files 16] [--jobs 7]

CORPUS holds one folder per speaker of stereo .wav files: speech in the first channel, EGG in the second.
The reference instants are the closing instants that egg_to_oq() finds in the EGG.  Each constant is varied
on its own around the values that gci() uses, on `--files` files per speaker ("dev"); the values that
do best are then combined and checked on a different set of files of the same speakers ("test").

Scores follow Drugman & Dutoit: of the reference cycles, the share with exactly one detected instant
(identification), none (miss) or several (false alarm), and the share of all cycles that have one instant within
0.25 ms of the reference (hit).  The delay from the glottis to the microphone is taken from the values that gci()
uses now, one delay for each speaker.

The "gloat" settings are those of SEDREAMS_GCIDetection.m in Drugman's GLOAT toolbox, where they differ from
gci(): the search range around ratioGCI, the threshold on residual peaks, no threshold on the mean-based signal,
the smoothing width, the high-pass filter and the LPC residual.
"""
import argparse
import glob
import importlib
import inspect
import os
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import (argrelmax, argrelmin, butter, buttord, ellip, ellipord, filtfilt, find_peaks, lfilter,
                          sosfiltfilt, windows)

import phonlab as phon

FS = 16000
BASE = dict(mbs_th=0.3, resid_th=0.3, window=0.3, width=1.4, passband=50.0, order=None, ratio=None, f0="file",
            after=None, highpass="butter", resid="phonlab")
GLOAT = dict(mbs_th=-np.inf, resid_th=0.4, window=0.25, after=0.35, width=1.6, highpass="ellip", resid="gloat")
SWEEP = dict(mbs_th=[-1.0, 0.0, 0.05, 0.1, 0.2, 0.4, 0.5],
             resid_th=[0.05, 0.1, 0.2, 0.4, 0.5],
             window=[0.15, 0.2, 0.25, 0.35, 0.4, 0.45],
             width=[1.0, 1.2, 1.6, 1.75, 2.0],
             passband=[20.0, 35.0, 70.0, 100.0],
             order=[10, 12, 14, 16, 18, 20],
             ratio=[0.2, 0.3, 0.4, 0.5, 0.6],     # a fixed ratioGCI instead of the estimate
             f0=[170.0],                           # gci()'s default f0median instead of the file's
             after=[0.35, 0.4],                    # search further after ratioGCI than before it
             highpass=["ellip"],
             resid=["gloat"])


def egg_closures():
    """egg_to_oq(), made to return the sample numbers of its closing instants as well."""
    module = importlib.import_module("phonlab.artic.egg2oq_")
    src = inspect.getsource(module.egg_to_oq)
    assert src.rstrip().endswith("return df")
    src = src[src.index("def egg_to_oq"):].rstrip() + ", degg_peaks[0]\n"
    ns = dict(vars(module))
    exec(src, ns)
    return lambda egg, fs: ns["egg_to_oq"](egg, fs)[1] / fs


def mean_based_signal(y, f0, width, passband, highpass):
    """get_mbs() of gci.py, with its two constants as arguments."""
    half = round(0.5 * width * round(FS / f0))
    mbs = filtfilt(windows.blackman(2 * half + 1), 1, y)
    band = min(passband, 0.5 * f0)
    if highpass == "ellip":
        n, wp = ellipord(band, 0.6 * band, 3, 60, fs=FS)
        mbs = sosfiltfilt(ellip(n, 3, 60, wp, "hp", output="sos", fs=FS), mbs)
    else:
        n, wp = buttord(band, 0.6 * band, 3, 60, fs=FS)
        mbs = sosfiltfilt(butter(n, wp, "hp", output="sos", fs=FS), mbs)
    return mbs / np.max(np.abs(mbs))


def gloat_residual(y):
    """GetLPCresidual.m of GLOAT: autocorrelation LPC, 25 ms Hann frames every 5 ms, order fs/1000 + 2."""
    length, hop, order = round(0.025 * FS), round(0.005 * FS), FS // 1000 + 2
    y = np.asarray(y, dtype=float)
    hann = np.hanning(length + 3)[1:-1]
    res = np.zeros(len(y))
    for start in range(0, len(y) - length - 1, hop):
        seg = y[start:start + length + 1] * hann
        if not np.any(seg):
            continue
        r = np.correlate(seg, seg, "full")[length:length + order + 1]
        e = lfilter(np.concatenate([[1.0], solve_toeplitz(r[:-1], -r[1:])]), 1.0, seg)
        res[start:start + length + 1] += e * np.sqrt(np.sum(seg**2) / np.sum(e**2))
    return res / np.max(np.abs(res))


def instants(mbs, resid, mbs_th, resid_th, window, ratio, after):
    """Steps 3 and 4 of gci(): estimate ratioGCI, then take the residual peak of each cycle."""
    imax = argrelmax(mbs)[0]
    imin = argrelmin(mbs)[0]
    imax = imax[imax > imin[0]]
    imin = imin[imin < imax[-1]]
    if ratio is None:
        rp = find_peaks(resid, height=resid_th * np.max(np.abs(resid)))[0]
        i = np.clip(np.searchsorted(imin, rp), 1, len(imin) - 1)
        q = np.where(rp - imin[i - 1] <= imin[i] - rp, i - 1, i)     # the nearest valley (the first if tied)
        q = np.minimum(q, len(imax) - 1)
        rel = (rp - imin[q]) / (imax[q] - imin[q])
        rel = rel[(mbs[imax[q]] > mbs_th) & (rel > 0) & (rel < 1)]
        ratio = np.median(rel) if len(rel) else 0.5
    found = []
    after = window if after is None else after
    for k in range(min(len(imin), len(imax))):
        t = imax[k] - imin[k]
        start = max(imin[k] + round((ratio - window) * t), 1)
        stop = min(imin[k] + round((ratio + after) * t), len(resid))
        if start < stop and resid[start:stop].max() > 0.0:
            found.append(start + np.argmax(resid[start:stop]))
    return np.array(found) / FS


class Recording:
    """One file, or several joined, with the parts of the analysis that are shared between settings."""

    def __init__(self, paths, closures):
        audio, egg = [], []
        for p in paths:
            a, e, fs = phon.loadsig(p, chansel=[0, 1])
            audio.append(a)
            egg.append(e)
        self.ref = closures(np.concatenate(egg), fs)
        self.y = phon.prep_audio(np.concatenate(audio), fs, target_fs=FS, preemph=0)[0]
        f0 = phon.get_f0(self.y, FS, scale=None)
        vad = phon.VAD(self.y, FS, scale=None)
        voiced = np.interp(f0.sec, vad.sec, vad.probv) > 0.8
        self.f0 = float(np.median(f0.f0[voiced])) if voiced.any() else 170.0
        self.cache = {}

    def run(self, **change):
        p = {**BASE, **change}
        f0 = self.f0 if p["f0"] == "file" else p["f0"]
        order = p["order"]
        if order is None:    # as in gci()
            low = FS // 1000 + 2
            order = low if f0 < 190 else low - 2 if f0 < 250 else low - 4 if f0 < 300 else low - 6
        km, kr = ("mbs", f0, p["width"], p["passband"], p["highpass"]), ("resid", order, p["resid"])
        if km not in self.cache:
            self.cache[km] = mean_based_signal(self.y, f0, p["width"], p["passband"], p["highpass"])
        if kr not in self.cache:
            self.cache[kr] = (gloat_residual(self.y) if p["resid"] == "gloat"
                              else phon.lpcresidual(self.y, FS, FS, order=order, length=0.025, scale=True,
                                                    fix_polarity=False)[0])
        return instants(self.cache[km], self.cache[kr], p["mbs_th"], p["resid_th"], p["window"], p["ratio"],
                        p["after"])


def errors_to_reference(ref, found, delay):
    """(identified, missed, false alarm) cycle counts, and the timing errors of the identified cycles."""
    found = np.sort(found) - delay
    mid = (ref[1:] + ref[:-1]) / 2
    lo, hi = mid[:-1], mid[1:]
    cycle = (hi - lo) < 0.02                                      # not across a pause or voiceless stretch
    first = np.searchsorted(found, lo)
    n = np.searchsorted(found, hi) - first
    one = cycle & (n == 1)
    return (np.array([one.sum(), (cycle & (n == 0)).sum(), (cycle & (n > 1)).sum()]),
            found[first[one]] - ref[1:-1][one])


def speaker_delay(recordings):
    """The median time from an EGG closing instant to the instant that gci() finds now."""
    d = []
    for r in recordings:
        found = np.sort(r.run())
        for delay in (0.0008,):                                   # a first guess, then measured
            d.extend(errors_to_reference(r.ref, found, delay)[1] + delay)
    return float(np.median(d))


def score(recordings, delay, settings):
    out = {}
    for name, change in settings.items():
        counts, errs = np.zeros(3), []
        for r in recordings:
            c, e = errors_to_reference(r.ref, r.run(**change), delay)
            counts += c
            errs.append(e)
        e = np.concatenate(errs)
        out[name] = (counts, int(np.sum(np.abs(e) < 0.00025)), int(np.sum(np.abs(e) < 0.001)))
    return out


def speaker(args):
    paths, settings, delay, joined = args
    warnings.simplefilter("ignore")
    closures = egg_closures()
    recs = [Recording(paths, closures)] if joined else [Recording([p], closures) for p in paths]
    if delay is None:
        delay = speaker_delay(recs)
    return score(recs, delay, settings), delay


def table(results, title, base="now"):
    print(f"\n{title}\n{'setting':34s} hit%   ident%  miss%  false%  within 1ms%   speakers better/worse (hit)")
    for name in results[0]:
        c = sum(r[name][0] for r in results)
        hit, ms = sum(r[name][1] for r in results), sum(r[name][2] for r in results)
        h = [r[name][1] / r[name][0].sum() - r[base][1] / r[base][0].sum() for r in results]
        p = 100 * c / c.sum()
        print(f"{name:34s} {100 * hit / c.sum():5.2f}  {p[0]:6.2f}  {p[1]:5.2f}  {p[2]:6.2f}  {100 * ms / c.sum():8.2f}"
              f"        {sum(v > 0.001 for v in h)}/{sum(v < -0.001 for v in h)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--files", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    speakers = sorted(d for d in glob.glob(a.corpus + "/*") if os.path.isdir(d))
    split = {"dev": [], "test": []}
    for d in speakers:
        files = sorted(glob.glob(d + "/*.wav"))
        step = max(len(files) // a.files, 1)
        split["dev"].append(files[::step][:a.files])
        split["test"].append(files[step // 2::step][:a.files])

    settings = {"now": {}, "gloat": GLOAT}
    for key, values in SWEEP.items():
        for v in values:
            settings[f"{key} = {v}"] = {key: v}
    with Pool(a.jobs) as pool:
        out = pool.map(speaker, [(f, settings, None, False) for f in split["dev"]], chunksize=1)
        dev, delays = [o[0] for o in out], [o[1] for o in out]
        print("delay from EGG closing to detected instant, ms:", np.round(1000 * np.array(delays), 2))
        table(dev, f"dev: one constant at a time ({sum(map(len, split['dev']))} files)")

        hits = {n: sum(r[n][1] for r in dev) / sum(r[n][0].sum() for r in dev) for n in settings}
        best = {}
        for key, values in SWEEP.items():
            if key in ("ratio", "f0"):
                continue
            top = max((f"{key} = {v}" for v in values), key=hits.get)
            if hits[top] > hits["now"] + 0.002:        # worth at least 0.2 points
                best.update(settings[top])
        combos = {"now": {}, "gloat": GLOAT, f"combined {best}": best, "combined, no mbs threshold": {**best, "mbs_th": -1.0},
                  "no mbs threshold": {"mbs_th": -1.0}}
        out = pool.map(speaker, [(f, combos, d, False) for f, d in zip(split["test"], delays)], chunksize=1)
        table([o[0] for o in out], f"test: other files ({sum(map(len, split['test']))} files)")

        joined = {"now": {}, **{f"mbs_th = {v:g}": {"mbs_th": v} for v in SWEEP["mbs_th"]},
                  **{f"resid_th = {v:g}": {"resid_th": v} for v in SWEEP["resid_th"]}, f"combined {best}": best}
        out = pool.map(speaker, [(f, joined, d, True) for f, d in zip(split["test"], delays)], chunksize=1)
        table([o[0] for o in out], "test files of each speaker joined into one recording")


if __name__ == "__main__":
    main()
