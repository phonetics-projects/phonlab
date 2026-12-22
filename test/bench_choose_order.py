"""Benchmark: how well do the ways of choosing the LPC order give accurate formants?

Uses the Deng et al. (2006) TIMIT VTR database of hand edited formant tracks
(https://github.com/phonetics-projects/VTRFormants) as the reference, and LPC_formants() as the tracker.

For every file, LPC_formants() is run with every LPC order in GRID, and the error of F1-F3 against the VTR
tracks is measured in the frames of vowels.  Then each "rule" for choosing the order (choose_order()
itself, BIC rules with different numbers of frames, ranges of orders, residual weightings and criteria, a
rule that does not use the residual at all and looks for stable formant tracks, a fixed order, and the best
order for each file in hindsight) is scored with the error of the order that it chooses.  So the question
that is answered is: does the rule choose orders that give accurate formants?

    python test/bench_choose_order.py VTR_DIR OUT_DIR [--max-files N] [--jobs J]

VTR_DIR is the `VTR_phonlab` directory of the VTRFormants repository.  The per-file results are written to
OUT_DIR, and the summary tables are printed.
"""
import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from librosa import lpc, util
from scipy.signal import find_peaks, lfilter
from scipy.stats import spearmanr

import phonlab as phon
from phonlab.acoustic.amp_env import amplitude_envelope

SR = 12000          # the rate at which LPC_formants() analyzes, and so the rate that choose_order() sees
PREEMPH = 0.94
LENGTH = 0.03
GRID = list(range(8, 23, 2))     # the orders for which formants are tracked and scored
VOWELS = {"iy", "ih", "eh", "ey", "ae", "aa", "aw", "ay", "ah", "ao", "oy", "ow", "uh", "uw", "ux", "er", "ax",
          "ix", "axr", "ax-h"}
MAX_FRAMES = 30
WEIGHTS = ["none", "huber", "hard"]
CRITERIA = ["BIC", "AIC"]
ORACLE = "oracle (best order for each file, range 10-18)"


# ---------------------------------------------------------------------------------------------
# the reference tracks and the error of the tracker
# ---------------------------------------------------------------------------------------------

def vowel_mask(tg_path, t):
    ph = phon.tg_to_df(tg_path)[0]
    mask = np.zeros(len(t), dtype=bool)
    for t1, t2, lab in zip(ph["t1"], ph["t2"], ph["phone"]):
        if lab in VOWELS:
            mask |= (t >= t1) & (t < t2)
    return mask


def track_errors(df, ref, mask):
    """Sums of the errors in the vowel frames.  A missing formant counts as a relative error of 1."""
    t = df["sec"].to_numpy()
    out = {"n": int(mask.sum())}
    for k in (1, 2, 3):
        r = np.interp(t, ref["sec"], ref[f"F{k}"])[mask]
        f = df[f"F{k}"].to_numpy()[mask] if f"F{k}" in df else np.full(mask.sum(), np.nan)
        miss = np.isnan(f)
        rel = np.where(miss, 1.0, np.abs(f - r) / r)
        hz = np.abs(f - r)
        out[f"rel{k}"] = float(np.sum(np.minimum(rel, 1.0)))
        out[f"hz{k}"] = float(np.sum(hz[~miss]))
        out[f"nok{k}"] = int((~miss).sum())
    return out


def stability(df, loud):
    """Mean relative change of F1-F3 from frame to frame, in loud frames (no reference needed)."""
    both = loud[1:] & loud[:-1]
    if both.sum() < 3:
        return np.nan
    tot, n = 0.0, 0
    for k in (1, 2, 3):
        f = df[f"F{k}"].to_numpy()
        with np.errstate(all="ignore"):
            d = np.abs(np.diff(f)) / f[:-1]
        d = np.where(np.isnan(d), 1.0, np.minimum(d, 1.0))[both]
        tot += d.sum()
        n += len(d)
    return tot / n


# ---------------------------------------------------------------------------------------------
# the frames of choose_order(), and the BIC / AIC terms of each frame, order and weighting
# ---------------------------------------------------------------------------------------------

def frame_centers(x, fs, n_frames=MAX_FRAMES, length=LENGTH):
    """The centers of the frames, highest peak first.  (choose_order() also leaves out frames
    that are far below the loudest one, and searches long signals in stretches.)"""
    bounds = [120, 3000]
    if bounds[1] >= fs / 2:
        bounds[1] = 0.9 * fs / 2
    env, fs = amplitude_envelope(x, fs, target_fs=fs, bounds=bounds, scale=None)
    half = int(fs * length) // 2
    gap = max(int(0.1 * fs), 1)
    peaks, _ = find_peaks(env, distance=gap)
    if len(peaks) == 0 or env[peaks].max() < env.max():
        peaks = np.append(peaks, np.argmax(env))
    c = []
    for i in peaks[np.argsort(-env[peaks], kind="stable")]:
        if len(c) < n_frames and all(abs(i - k) >= gap for k in c):
            c.append(int(i))
    if len(c) < n_frames:
        hop = max(half, 1)
        grid = np.arange(0, len(env), hop)
        for i in grid[np.argsort(-env[grid], kind="stable")]:
            if len(c) >= n_frames:
                break
            if all(abs(i - k) >= hop for k in c):
                c.append(int(i))
    return c, half


def frame_terms(x, centers, half, orders):
    """terms[w][crit] is an array (frames, orders) of the BIC or AIC of each frame."""
    terms = {w: {c: np.zeros((len(centers), len(orders))) for c in CRITERIA + ["L", "N"]} for w in WEIGHTS}
    tiny = np.finfo(float).tiny
    for j, i in enumerate(centers):
        start = i - half
        if start < 0 or i + half > len(x):
            start = min(max(start, 0), max(len(x) - 2 * half, 0))
        fr = x[start:start + 2 * half]
        for k, o in enumerate(orders):
            r = lfilter(lpc(fr, order=o), [1.0], fr)[o:]
            sd = np.std(r)
            for w in WEIGHTS:
                if w == "none" or sd == 0:
                    wt = np.ones(len(r))
                elif w == "huber":
                    wt = np.minimum(1.0, 1.5 * sd / np.maximum(np.abs(r), tiny))
                else:
                    wt = (np.abs(r) <= 1.5 * sd).astype(float)
                sw = max(wt.sum(), 2.0)
                s2 = max(np.sum(wt * r * r) / max(wt.sum(), tiny), tiny)
                terms[w]["L"][j, k] = sw * np.log(s2)     # the fit term, and the number of samples that count
                terms[w]["N"][j, k] = sw
                terms[w]["BIC"][j, k] = sw * np.log(s2) + o * np.log(sw)
                terms[w]["AIC"][j, k] = sw * np.log(s2) + 2 * o
    return terms


# ---------------------------------------------------------------------------------------------
# one file
# ---------------------------------------------------------------------------------------------

def process(args):
    base, rel = args
    warnings.simplefilter("ignore")
    try:
        x, fs = phon.loadsig(base + ".wav", chansel=[0])
        ref = pd.read_csv(base + ".csv")
        xp, fsp = phon.prep_audio(x, fs, target_fs=SR, preemph=PREEMPH, scale=True, verbose=False)
        # the frames of LPC_formants()
        flen = int(fsp * LENGTH)
        hop = int(round(0.01 * fsp))
        frames = util.frame(xp, frame_length=flen, hop_length=hop, axis=0)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        loud = 20 * np.log10(np.maximum(rms, 1e-12)) > 20 * np.log10(rms.max()) - 25
        res = {"file": rel, "orders": {}}
        mask = None
        for o in GRID:
            df = phon.LPC_formants(x, fs, preemph=PREEMPH, order=o, step=0.01, length=LENGTH)
            if mask is None:
                mask = vowel_mask(base + ".TextGrid", df["sec"].to_numpy())
                if mask.sum() < 5:
                    return {"file": rel, "skip": "few vowel frames"}
            e = track_errors(df, ref, mask)
            e["stab"] = stability(df, loud)
            res["orders"][o] = e
        centers, half = frame_centers(xp, fsp)
        res["terms"] = frame_terms(xp, centers, half, GRID)
        res["n_centers"] = len(centers)
        res["choose_order"] = phon.choose_order(xp, fsp)   # the function as it is now
        res["dur"] = len(x) / fs
        return res
    except Exception as exc:  # report and go on
        return {"file": rel, "skip": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------------------------
# the rules, and the scoring
# ---------------------------------------------------------------------------------------------

def rules():
    """name -> function(result) -> the chosen order."""
    R = {"phon.choose_order()": lambda res: res["choose_order"]}
    ranges = {"10-18": (10, 18), "8-18": (8, 18), "12-18": (12, 18), "10-14": (10, 14), "8-22": (8, 22),
              "10-22": (10, 22)}

    def make(rng, nf, w, crit):
        lo, hi = rng
        cols = [k for k, o in enumerate(GRID) if lo <= o <= hi]

        def f(res):
            t = res["terms"][w][crit][:nf].sum(axis=0)
            return GRID[cols[int(np.argmin(t[cols]))]]
        return f

    for rn, rng in ranges.items():
        for nf in (1, 3, 10, 30):
            R[f"BIC range={rn} n_frames={nf} weights=none"] = make(rng, nf, "none", "BIC")
    for w in ("huber", "hard"):
        for nf in (1, 10, 30):
            R[f"BIC range=10-18 n_frames={nf} weights={w}"] = make((10, 18), nf, w, "BIC")
    for nf in (1, 10, 30):
        R[f"AIC range=10-18 n_frames={nf} weights=none"] = make((10, 18), nf, "none", "AIC")
    for o in (10, 12, 14, 16, 18):
        R[f"fixed order {o}"] = (lambda oo: lambda res: oo)(o)

    def stable(res):
        s = {o: res["orders"][o]["stab"] for o in range(10, 19, 2)}
        s = {o: v for o, v in s.items() if not np.isnan(v)}
        return min(s, key=s.get) if s else 14
    R["stable formant tracks (no residual) range=10-18"] = stable

    def oracle(res):
        err = {o: res["orders"][o]["rel1"] + res["orders"][o]["rel2"] + res["orders"][o]["rel3"]
               for o in range(10, 19, 2)}
        return min(err, key=err.get)
    R[ORACLE] = oracle
    return R


def pooled(results, chooser):
    n = 0
    rel = np.zeros(3)
    hz = np.zeros(3)
    nok = np.zeros(3)
    per_file = []
    chosen = []
    for res in results:
        o = chooser(res)
        chosen.append(o)
        e = res["orders"][o]
        n += e["n"]
        for k in (1, 2, 3):
            rel[k - 1] += e[f"rel{k}"]
            hz[k - 1] += e[f"hz{k}"]
            nok[k - 1] += e[f"nok{k}"]
        per_file.append(sum(e[f"rel{k}"] for k in (1, 2, 3)) / (3 * e["n"]))
    return {"MRE %": 100 * rel.sum() / (3 * n), "F1 Hz": hz[0] / nok[0], "F2 Hz": hz[1] / nok[1],
            "F3 Hz": hz[2] / nok[2], "missing %": 100 * (1 - nok.sum() / (3 * n)),
            "per-file MRE %": 100 * float(np.mean(per_file)), "mean order": float(np.mean(chosen))}, per_file, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vtr_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    work = []
    for root, _, files in sorted(os.walk(a.vtr_dir)):
        for f in sorted(files):
            if f.endswith(".wav"):
                b = os.path.join(root, f[:-4])
                if all(os.path.exists(b + e) for e in (".csv", ".TextGrid")):
                    work.append((b, os.path.relpath(b, a.vtr_dir)))
    if a.max_files:
        work = work[::max(len(work) // a.max_files, 1)][:a.max_files]
    print(f"{len(work)} files", flush=True)
    with Pool(a.jobs) as p:
        results = []
        for i, r in enumerate(p.imap(process, work, chunksize=2)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1} files", flush=True)
    skipped = [r for r in results if "skip" in r]
    results = [r for r in results if "skip" not in r]
    print(f"{len(results)} files scored, {len(skipped)} skipped")
    for r in skipped[:5]:
        print("   skipped", r["file"], r["skip"])
    pd.to_pickle(results, os.path.join(a.out_dir, "results.pkl"))
    report(results, a.out_dir)


def report(results, out_dir):
    R = rules()
    rows = []
    for o in GRID:
        s, _, _ = pooled(results, lambda res, o=o: o)
        rows.append({"order": o, **s})
    fixed = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print("\nError of each fixed LPC order (frames of vowels, all files; MRE = mean relative error of F1-F3):")
    print(fixed.round(2).to_string(index=False))
    fixed.to_csv(os.path.join(out_dir, "fixed_orders.csv"), index=False)

    orc = pooled(results, R[ORACLE])[1]
    rows = []
    for name, ch in R.items():
        s, per_file, chosen = pooled(results, ch)
        regret = 100 * float(np.mean(np.array(per_file) - np.array(orc)))
        rows.append({"rule": name, **s, "regret vs oracle %": regret})
    table = pd.DataFrame(rows)
    print("\nError at the order chosen by each rule (sorted by MRE):")
    print(table.sort_values("MRE %").round(2).to_string(index=False))
    table.to_csv(os.path.join(out_dir, "rules.csv"), index=False)

    sexes = {"f": [r for r in results if os.path.basename(os.path.dirname(r["file"])).startswith("f")],
             "m": [r for r in results if os.path.basename(os.path.dirname(r["file"])).startswith("m")]}
    key = ["BIC range=10-18 n_frames=1 weights=none", "BIC range=10-18 n_frames=10 weights=none",
           "BIC range=8-18 n_frames=10 weights=none", "stable formant tracks (no residual) range=10-18",
           "fixed order 12", "fixed order 14", ORACLE]
    print("\nBy speaker sex (MRE %, mean order):")
    for sx, rs in sexes.items():
        for k in key:
            s, _, chosen = pooled(rs, R[k])
            print(f"  {sx} ({len(rs)} files)  {k:55s} {s['MRE %']:.2f}  order {s['mean order']:.1f}")

    rho = {"BIC (10 frames)": [], "stable tracks": []}
    for res in results:
        os_ = list(range(10, 19, 2))
        err = [sum(res["orders"][o][f"rel{k}"] for k in (1, 2, 3)) / res["orders"][o]["n"] for o in os_]
        cols = [GRID.index(o) for o in os_]
        bic = res["terms"]["none"]["BIC"][:10].sum(axis=0)[cols]
        st = [res["orders"][o]["stab"] for o in os_]
        if np.std(err) > 0 and np.std(bic) > 0:
            rho["BIC (10 frames)"].append(spearmanr(bic, err)[0])
        if np.std(err) > 0 and not np.any(np.isnan(st)) and np.std(st) > 0:
            rho["stable tracks"].append(spearmanr(st, err)[0])
    print("\nSpearman correlation, within each file, between the criterion and the formant error across orders"
          " 10-18 (positive = lower criterion goes with lower error):")
    for k, v in rho.items():
        v = np.array(v)
        print(f"  {k:18s} files={len(v)}  median rho={np.median(v):.2f}  mean={np.mean(v):.2f}  "
              f"share with rho>0.5: {100 * np.mean(v > 0.5):.0f}%  share with rho<0: {100 * np.mean(v < 0):.0f}%")

    print("\nOrders chosen (counts of files):")
    for k in ["BIC range=10-18 n_frames=1 weights=none", "BIC range=10-18 n_frames=10 weights=none",
              "BIC range=8-22 n_frames=10 weights=none", "stable formant tracks (no residual) range=10-18", ORACLE]:
        c = pd.Series([R[k](r) for r in results]).value_counts().sort_index()
        print(f"  {k:55s} " + " ".join(f"{o}:{n}" for o, n in c.items()))


if __name__ == "__main__":
    main()
