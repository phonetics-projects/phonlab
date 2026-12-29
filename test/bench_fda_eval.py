"""Validate phonlab's EGG analysis and f0 trackers against the FDA evaluation database.

The corpus is Paul Bagshaw's "Fundamental Frequency Determination Algorithm (FDA) Evaluation Database",
Centre for Speech Technology Research, University of Edinburgh
(https://www.cstr.ed.ac.uk/research/projects/fda/).  Cite it as:

    Bagshaw, P.C., Hiller, S. and Jack, M.A. (1993) Enhanced pitch tracking and the processing of F0
    contours for computer aided intonation teaching.  Proc. Eurospeech 1993, 1003-1006.
    doi:10.21437/Eurospeech.1993-241

It has a male (`rl`) and a female (`sb`) talker.  For each sentence there is speech (`*.wav`), laryngograph
(`*_lar.wav`) and a reference f0 contour (`*.fx`).  The corpus is not part of this repository.

    python test/bench_fda_eval.py /path/to/fda_eval [--out DIR]

About the reference: each row of a `.fx` file is (time in ms, f0) for *one glottal period*, and the time
is the midpoint of the period.  The pitch marks that bound the period are therefore time -/+ 0.5/f0
(adjacent rows share a mark).  The marks fall on the peak of the laryngograph signal (maximum contact),
which follows the dEGG closing peak that `egg_to_oq()` uses by a fraction of a millisecond.

Test 1: f0 and glottal closing instants (GCI) from `phon.egg_to_oq()`.
Test 2: f0 from the audio pitch trackers, with their default `f0_range` and with a range fitted to the
talker (Hirst, 2012): [0.75*q25, 1.5*q75] of f0 in the frames that `phon.VAD()` calls voiced, where f0
is from `phon.get_f0()` with its defaults.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # use this source tree
import phonlab as phon
from phonlab.acoustic.get_f0_ import get_f0_ac    # not exported by phonlab

TALKERS = ['rl', 'sb']
GRID = 0.005          # seconds between the times at which trackers are scored
GROSS = 0.2           # gross f0 error: more than 20% from the reference (as in the FDA's compf0)
MATCH_TOL = 0.002     # seconds: a proposed GCI and a reference mark further apart than this don't match

TRACKERS = {
    'get_f0':     phon.get_f0,
    'get_f0_ac':  get_f0_ac,
    'get_f0_srh': phon.get_f0_srh,
    'get_f0_acd': phon.get_f0_acd,
    'get_f0_shs': phon.get_f0_shs,
    'CPP':        phon.CPP,
    'HNR':        phon.HNR,
}


# ---------------------------------------------------------------- the reference
def read_fx(path):
    """The periods in a .fx file: an array of (start, end, f0), in seconds and Hz."""
    body = Path(path).read_bytes().split(b'\x0c', 1)[1].decode('ascii')
    periods = []
    for line in body.split('\n'):
        line = line.strip()
        if line and line != '=':
            t, f0 = (float(v) for v in line.split()[:2])
            periods.append((t/1000 - 0.5/f0, t/1000 + 0.5/f0, f0))
    return np.array(periods)


def reference_marks(periods):
    marks = np.sort(periods[:, :2].ravel())
    return marks[np.concatenate(([True], np.diff(marks) > 0.0005))]   # shared marks once


def reference_f0(periods, times):
    """Reference f0 at `times`: linear between period midpoints, NaN outside all periods."""
    start, end, f0 = periods.T
    mid = (start + end)/2
    out = np.full(len(times), np.nan)
    # contiguous runs of periods
    run = np.concatenate(([0], np.cumsum(np.abs(start[1:] - end[:-1]) > 0.0005)))
    for r in np.unique(run):
        k = run == r
        inside = (times >= start[k][0]) & (times <= end[k][-1])
        out[inside] = np.interp(times[inside], mid[k], f0[k])
    return out


# ---------------------------------------------------------------- statistics
def f0_stats(ref, est):
    """Errors of `est` (Hz) at times where `ref` is defined; NaN in `est` counts against coverage."""
    ok = np.isfinite(ref) & np.isfinite(est)
    r, e = ref[ok], est[ok]
    rel = (e - r)/r
    fine = np.abs(rel) <= GROSS
    corr = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 2 else np.nan
    return {
        'n': int(ok.sum()),
        'coverage_%': 100*ok.sum()/np.isfinite(ref).sum(),
        'rmse_Hz': np.sqrt(np.mean((e - r)**2)),
        'corr': corr(r, e),
        'gross_%': 100*np.mean(~fine),
        'high_%': 100*np.mean(rel > GROSS),
        'low_%': 100*np.mean(rel < -GROSS),
        'fine_rmse_Hz': np.sqrt(np.mean((e - r)[fine]**2)),
        'fine_corr': corr(r[fine], e[fine]),
        'median_err_Hz': np.median(e - r),
    }


# ---------------------------------------------------------------- test 1
def run_egg_to_oq(egg, fs, **kwargs):
    """`phon.egg_to_oq()`, also returning the GCI times (s) that it found internally."""
    found = []
    original = scipy.signal.find_peaks

    def recording_find_peaks(*args, **kw):
        result = original(*args, **kw)
        found.append(result[0])
        return result

    scipy.signal.find_peaks = recording_find_peaks
    try:
        df = phon.egg_to_oq(egg, fs, **kwargs)
    finally:
        scipy.signal.find_peaks = original
    assert len(found) == 1, 'egg_to_oq() no longer finds GCIs with a single find_peaks() call'
    return df, found[0]/fs


def match_marks(ref, est, tol):
    """One-to-one matching, closest pairs first.  Returns index arrays (i_ref, i_est)."""
    pairs = []
    for i, t in enumerate(ref):
        for j in range(np.searchsorted(est, t - tol), np.searchsorted(est, t + tol, 'right')):
            pairs.append((abs(est[j] - t), i, j))
    used_r, used_e, out = set(), set(), []
    for _, i, j in sorted(pairs):
        if i not in used_r and j not in used_e:
            used_r.add(i), used_e.add(j)
            out.append((i, j))
    out = np.array(sorted(out), dtype=int).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def test_egg(corpus, out):
    max_period = 1/60     # egg_to_oq's default lowest f0
    files = {s: [] for s in TALKERS}
    for s in TALKERS:
        for fx in sorted((corpus/s).glob('*.fx')):
            egg, fs = phon.loadsig(str(fx.with_name(fx.stem + '_lar.wav')), chansel=[0])
            df, gci = run_egg_to_oq(egg, fs)
            # GCIs that are within one period of a neighbour (what egg_to_oq calls voiced)
            near = np.diff(gci) <= max_period
            periodic = gci[np.concatenate(([False], near)) | np.concatenate((near, [False]))]
            files[s].append((fx.stem, read_fx(fx), df, gci, periodic))

    gci_rows, f0_rows, shift_rows, mismatches = [], [], [], []
    for s in TALKERS + ['all']:
        group = sum(files.values(), []) if s == 'all' else files[s]

        # ---- GCI times
        for label, column in (('all dEGG peaks', 3), ('periodic peaks', 4)):
            for tol in (0.001, MATCH_TOL, 0.003):
                t_ref, t_est, per_ref, per_est = [], [], [], []
                n_ref = n_est = extra_in = extra_out = 0
                for item in group:
                    name, periods, est = item[0], item[1], item[column]
                    ref = reference_marks(periods)
                    i, j = match_marks(ref, est, tol)
                    t_ref.append(ref[i]), t_est.append(est[j])
                    n_ref += len(ref)
                    n_est += len(est)
                    extra = np.setdiff1d(np.arange(len(est)), j)
                    in_voiced = np.array([np.any((est[k] >= periods[:, 0] - tol) & (est[k] <= periods[:, 1] + tol))
                                          for k in extra], dtype=bool)
                    extra_in += int(in_voiced.sum())
                    extra_out += int((~in_voiced).sum())
                    # periods: two adjacent reference marks matched to two adjacent proposed GCIs
                    adj = (np.diff(i) == 1) & (np.diff(j) == 1) & (np.diff(ref[i]) <= max_period)
                    per_ref.append(1/np.diff(ref[i])[adj]), per_est.append(1/np.diff(est[j])[adj])
                    if s != 'all' and tol == MATCH_TOL and column == 4:
                        for k in np.setdiff1d(np.arange(len(ref)), i):
                            mismatches.append((name, 'missed', ref[k]))
                        for k, v in zip(extra, in_voiced):
                            mismatches.append((name, 'extra_in_voiced' if v else 'extra_outside_voiced', est[k]))
                t_ref, t_est = np.concatenate(t_ref), np.concatenate(t_est)
                d = (t_est - t_ref)*1000
                lag = np.median(d)
                # correlation of times, pooled over files.  (Close to 1 by construction.)
                gci_rows.append({
                    'talker': s, 'gci_set': label, 'tol_ms': tol*1000,
                    'n_ref': n_ref, 'n_proposed': n_est, 'n_matched': len(d),
                    'missed': n_ref - len(d), 'missed_%': 100*(n_ref - len(d))/n_ref,
                    'extra_in_voiced': extra_in, 'extra_outside_voiced': extra_out,
                    'extra_%_of_proposed': 100*(n_est - len(d))/n_est,
                    'median_offset_ms': lag,
                    'rmse_ms': np.sqrt(np.mean(d**2)),
                    'rmse_offset_removed_ms': np.sqrt(np.mean((d - lag)**2)),
                    'time_corr': np.corrcoef(t_ref, t_est)[0, 1],
                })
                if tol == MATCH_TOL:
                    a, b = np.concatenate(per_ref), np.concatenate(per_est)
                    f0_rows.append({'talker': s, 'f0_from': f'matched GCI periods ({label})',
                                    **f0_stats(a, b)})

        # ---- the f0 column of egg_to_oq, at its frame times
        ref = np.concatenate([reference_f0(p, df.sec.to_numpy()) for _, p, df, _, _ in group])
        est = np.concatenate([df.f0.to_numpy() for _, _, df, _, _ in group])
        both = np.isfinite(ref)
        f0_rows.append({'talker': s, 'f0_from': 'egg_to_oq f0 column', **f0_stats(ref, est),
                        'ref_voiced_without_f0_%': 100*np.mean(~np.isfinite(est[both])),
                        'ref_unvoiced_with_f0_%': 100*np.mean(np.isfinite(est[~both]))})
        # ---- the same, comparing each frame with the reference at another time
        for ms in range(-15, 11):
            ref = np.concatenate([reference_f0(p, df.sec.to_numpy() + ms/1000) for _, p, df, _, _ in group])
            shift_rows.append({'talker': s, 'shift_ms': ms, **f0_stats(ref, est)})

    # ---- how the peak_height threshold trades missed for extra GCIs (all talkers pooled per talker)
    sweep_rows = []
    for s in TALKERS:
        for height in (0.08, 0.1, 0.12, 0.14, 0.16, 0.2, 0.25, 0.3):
            n_ref = n_est = n_match = 0
            for name, periods, *_ in files[s]:
                egg, fs = phon.loadsig(str(corpus/s/f'{name}_lar.wav'), chansel=[0])
                _, gci = run_egg_to_oq(egg, fs, peak_height=height)
                ref = reference_marks(periods)
                i, _ = match_marks(ref, gci, MATCH_TOL)
                n_ref, n_est, n_match = n_ref + len(ref), n_est + len(gci), n_match + len(i)
            sweep_rows.append({'talker': s, 'peak_height': height, 'missed_%': 100*(n_ref - n_match)/n_ref,
                               'extra_%_of_proposed': 100*(n_est - n_match)/n_est})
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out/'egg_peak_height_sweep.csv', index=False)

    gci_df, f0_df, shift_df = map(pd.DataFrame, (gci_rows, f0_rows, shift_rows))
    gci_df.to_csv(out/'egg_gci.csv', index=False)
    f0_df.to_csv(out/'egg_f0.csv', index=False)
    shift_df.to_csv(out/'egg_f0_time_shift.csv', index=False)
    pd.DataFrame(mismatches, columns=['file', 'type', 'sec']).to_csv(out/'egg_gci_mismatches.csv', index=False)

    print('\n=== Test 1: egg_to_oq GCIs ===')
    print(gci_df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n=== Test 1: GCIs by peak_height (default 0.14) ===')
    print(sweep_df.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print('\n=== Test 1: egg_to_oq f0 ===')
    print(f0_df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\n=== Test 1: best time shift of the egg_to_oq f0 column ===')
    print(shift_df.loc[shift_df.groupby('talker').fine_rmse_Hz.idxmin(),
                       ['talker', 'shift_ms', 'rmse_Hz', 'fine_rmse_Hz', 'corr', 'gross_%']]
          .to_string(index=False, float_format=lambda v: f'{v:.3f}'))


# ---------------------------------------------------------------- test 2
def hirst_range(audio):
    """[0.75*q25, 1.5*q75] of get_f0 (defaults) in VAD-voiced frames, pooled over a talker's files."""
    f0 = []
    for x, fs in audio:
        df = phon.get_f0(x, fs)
        vad = phon.VAD(x, fs)
        voiced = phon.align_timeseries(df[['sec']], vad, other_columns=['voiced']).voiced.to_numpy(dtype=bool)
        f0.append(df.f0.to_numpy()[voiced])
    q25, q75 = np.percentile(np.concatenate(f0), [25, 75])
    return [int(round(q25*0.75)), int(round(q75*1.5))], q25, q75


def nearest(df, times):
    """f0 of the frame of `df` nearest each time."""
    sec = df.sec.to_numpy(dtype=float)
    i = np.clip(np.searchsorted(sec, times), 1, len(sec) - 1)
    i -= (times - sec[i - 1]) < (sec[i] - times)
    return df.f0.to_numpy(dtype=float)[i]


def test_trackers(corpus, out):
    scores = {}    # (talker, tracker, range) -> ([reference], [estimate])
    ranges = []
    for s in TALKERS:
        fxs = sorted((corpus/s).glob('*.fx'))
        audio = [phon.loadsig(str(f.with_suffix('.wav')), chansel=[0]) for f in fxs]
        f0_range, q25, q75 = hirst_range(audio)
        ref_all = np.concatenate([read_fx(f)[:, 2] for f in fxs])
        ranges.append({'talker': s, 'q25': q25, 'q75': q75, 'low': f0_range[0], 'high': f0_range[1],
                       'ref_min': ref_all.min(), 'ref_q25': np.percentile(ref_all, 25),
                       'ref_q75': np.percentile(ref_all, 75), 'ref_max': ref_all.max()})
        for fx, (x, fs) in zip(fxs, audio):
            periods = read_fx(fx)
            results = {}
            for name, func in TRACKERS.items():
                results[name, 'default'] = func(x, fs)
                results[name, 'hirst'] = func(x, fs, f0_range=list(f0_range))
            # every tracker is scored at the same times: reference-voiced times that all of them cover
            t0 = max(d.sec.iloc[0] for d in results.values())
            t1 = min(d.sec.iloc[-1] for d in results.values())
            times = np.arange(0, len(x)/fs, GRID)
            times = times[(times >= t0) & (times <= t1)]
            ref = reference_f0(periods, times)
            times, ref = times[np.isfinite(ref)], ref[np.isfinite(ref)]
            for (name, setting), df in results.items():
                r, e = scores.setdefault((s, name, setting), ([], []))
                r.append(ref), e.append(nearest(df, times))

    rows = []
    for s in TALKERS + ['all']:
        for name in TRACKERS:
            for setting in ('default', 'hirst'):
                keys = [(t, name, setting) for t in (TALKERS if s == 'all' else [s])]
                ref = np.concatenate([a for k in keys for a in scores[k][0]])
                est = np.concatenate([a for k in keys for a in scores[k][1]])
                rows.append({'talker': s, 'tracker': name, 'f0_range': setting, **f0_stats(ref, est)})
    df, ranges = pd.DataFrame(rows), pd.DataFrame(ranges)
    df.to_csv(out/'trackers.csv', index=False)
    ranges.to_csv(out/'hirst_ranges.csv', index=False)

    print('\n=== Test 2: f0_range fitted to each talker ===')
    print(ranges.to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    print('\n=== Test 2: trackers against the reference, in reference-voiced frames ===')
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('corpus', type=Path, help='the fda_eval directory (containing rl/ and sb/)')
    parser.add_argument('--out', type=Path, default=Path('fda_eval_results'), help='where to write the CSV files')
    args = parser.parse_args()
    if not all(list((args.corpus/s).glob('*.fx')) for s in TALKERS):
        parser.error(f'no .fx files under {args.corpus}/rl and {args.corpus}/sb')
    args.out.mkdir(parents=True, exist_ok=True)
    test_egg(args.corpus, args.out)
    test_trackers(args.corpus, args.out)
