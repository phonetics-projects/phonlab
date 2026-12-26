"""Benchmark: which mean-based-signal threshold does gci() need?

gci() estimates `ratioGCI` from the residual peaks where the mean-based signal is above 0.3.  This script
tries several values of that threshold and compares the closure instants with those of an EGG signal.

    python test/bench_gci_threshold.py DIR [--audio 0] [--egg 1] [--invert-egg] [--chunk 5]

DIR holds stereo .wav files (searched recursively) with speech in one channel and EGG in the other.  The
reference instants are the peaks of the derivative of the EGG.  Use --invert-egg if larger contact is
negative in your recordings.  Scores follow Drugman & Dutoit: of the reference glottal cycles, the share with
exactly one detected instant (identification), none (miss) or several (false alarm), and the standard
deviation of the timing error.  The delay from the glottis to the microphone is removed as the median error
of each file.  Each file is scored whole and in chunks of --chunk seconds.
"""
import argparse
import glob
import importlib
import inspect
import warnings

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

import phonlab as phon

THRESHOLDS = [-1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]   # -1 keeps every residual peak
FS = 16000


def patched_gci():
    """gci() with the threshold replaced by TH[0]."""
    module = importlib.import_module("phonlab.acoustic.gci")
    src = inspect.getsource(module.gci)
    assert src.count("if mbs[imax[q]]>0.3:") == 1, "gci() has changed; update this script"
    ns = dict(vars(module), TH=[0.3])
    exec(src.replace("if mbs[imax[q]]>0.3:", "if mbs[imax[q]]>TH[0]:"), ns)
    return ns


def egg_instants(egg, fs, invert):
    """Times of the closure instants: the peaks of the derivative of the highpassed EGG."""
    sos = butter(4, 40, "hp", output="sos", fs=fs)
    d = np.diff(sosfiltfilt(sos, -egg if invert else egg), prepend=0)
    height = 0.2 * np.percentile(np.abs(d), 99.9)
    peaks, _ = find_peaks(d, height=height, distance=int(fs / 500))
    return peaks / fs


def score(ref, found):
    """Counts of (identified, missed, false alarm) cycles and the timing errors of the identified ones."""
    mid = (ref[1:] + ref[:-1]) / 2
    ident = miss = false = 0
    errors = []
    for i in range(1, len(ref) - 1):
        lo, hi = mid[i - 1], mid[i]
        if hi - lo > 0.025:      # a voiceless stretch or a pause, not one cycle
            continue
        n = found[(found >= lo) & (found < hi)]
        if len(n) == 1:
            ident += 1
            errors.append(n[0] - ref[i])
        elif len(n) == 0:
            miss += 1
        else:
            false += 1
    return np.array([ident, miss, false]), errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--audio", type=int, default=0)
    ap.add_argument("--egg", type=int, default=1)
    ap.add_argument("--invert-egg", action="store_true")
    ap.add_argument("--chunk", type=float, default=5.0)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    ns = patched_gci()
    totals = {(t, m): [np.zeros(3), [], []] for t in THRESHOLDS for m in ("whole", "chunks")}
    files = sorted(glob.glob(a.dir + "/**/*.wav", recursive=True))
    for path in files:
        *chans, fs = phon.loadsig(path)
        if len(chans) <= max(a.audio, a.egg):
            print("skipped (no EGG channel):", path)
            continue
        x, egg = chans[a.audio], chans[a.egg]
        ref = egg_instants(np.asarray(egg, float), fs, a.invert_egg)
        y, fsy = phon.prep_audio(x, fs, target_fs=FS, fix_polarity=True)
        f0 = phon.get_f0(y, fsy, scale=None)
        vad = phon.VAD(y, fsy, scale=None)
        voiced = np.interp(f0.sec, vad.sec, vad.probv) > 0.8
        if len(ref) < 10 or voiced.sum() < 5:
            print("skipped (too little voicing or EGG):", path)
            continue
        kw = dict(f0median=float(np.median(f0.f0[voiced])), scale=None, fix_polarity=False, normalize=False)
        size = int(a.chunk * fsy)
        starts = list(range(0, max(len(y) - fsy, 1), size))
        for t in THRESHOLDS:
            ns["TH"][0] = t
            for mode, spans in (("whole", [(0, len(y))]),
                                ("chunks", [(s, len(y) if s == starts[-1] else s + size) for s in starts])):
                found, ratios = [], []
                for s, e in spans:
                    df = ns["gci"](y[s:e], fsy, **kw)[0]
                    found.append(df.sec.to_numpy() + s / fsy)
                    ratios.append(df.attrs["ratioGCI"])
                counts, errors = score(ref, np.concatenate(found))
                if errors:
                    errors = np.array(errors) - np.median(errors)
                tot = totals[t, mode]
                tot[0] += counts
                tot[1].extend(errors)
                tot[2].append(np.std(ratios))
    print(f"{len(files)} files")
    print("threshold  input    identified  missed  false alarm  sd of error (ms)  within 0.25 ms  sd of ratioGCI")
    for (t, mode), (counts, errors, sds) in totals.items():
        if counts.sum() == 0:
            continue
        p = 100 * counts / counts.sum()
        e = 1000 * np.array(errors)
        print(f"{t:9.2f}  {mode:7s} {p[0]:9.1f}% {p[1]:6.1f}% {p[2]:10.1f}%  {e.std():15.3f}  "
              f"{100 * np.mean(np.abs(e) < 0.25):13.1f}%  {np.mean(sds):14.3f}")


if __name__ == "__main__":
    main()
