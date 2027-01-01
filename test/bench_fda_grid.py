"""f0 trackers on the FDA evaluation database: default, automatic and grid-searched `f0_range`.

    python test/bench_fda_grid.py /path/to/fda_eval [--noise babble] [--snr 5] [--out DIR]

"default" passes [60,400] to every tracker, "auto" passes `get_f0_range()` of all of the talker's files
joined together, and "grid" is the range [a*low, b*high] around the automatic one with the lowest RMSE for
that talker.  The grid search is tuned on the data it is scored on, so it shows the best that adjusting
`f0_range` could do, not what to expect.  Processing time is in milliseconds per second of audio, measured in
one process after the search, with the range already chosen.

With `--noise`, noise is mixed into the audio with `phon.add_noise()` at the signal-to-noise ratio `--snr`, and
everything, including the automatic and grid-searched ranges, is measured on the noisy audio.  Each file gets
the same stretch of noise in every run.
"""
import argparse
import random
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import bench_fda_eval as b

TRACKERS = ['get_f0', 'get_f0_srh', 'get_f0_acd', 'get_f0_shs', 'CPP', 'HNR']
DEFAULT = [60, 400]
LOW_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]     # the automatic lower limit is low: look well above it
HIGH_FACTORS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
EDGE = 0.05                    # seconds: the same scoring times for every setting, away from the file ends
REPEATS = 3                    # times each tracker is timed; the fastest is kept
audio = {}                     # per process: talker -> [(x, fs, times, reference f0)]


def load(arg):
    """`arg` is the corpus directory, or (directory, noise type, SNR in dB)."""
    corpus, noise, snr = arg if isinstance(arg, tuple) else (arg, None, None)
    warnings.filterwarnings('ignore')
    for i, s in enumerate(b.TALKERS):
        audio[s] = []
        for k, fx in enumerate(sorted((corpus/s).glob('*.fx'))):
            x, fs = b.phon.loadsig(str(fx.with_suffix('.wav')), chansel=[0])
            if noise:
                random.seed(1000*i + k)                        # which stretch of the noise is used
                y, fs = b.phon.add_noise(x, fs, noise, snr=snr)
                pad = int(fs/2)                                # add_noise() adds half a second at each end
                x = y[pad:pad + len(x)]
            times = np.arange(EDGE, len(x)/fs - EDGE, b.GRID)
            ref = b.reference_f0(b.read_fx(fx), times)
            audio[s].append((x, fs, times[np.isfinite(ref)], ref[np.isfinite(ref)]))


def run(job):
    """(reference, estimate) for one talker, tracker and f0_range."""
    talker, tracker, f0_range = job
    func = b.TRACKERS[tracker]
    ref, est = [], []
    for x, fs, times, r in audio[talker]:
        ref.append(r), est.append(b.nearest(func(x, fs, f0_range=list(f0_range)), times))
    return np.concatenate(ref), np.concatenate(est)


def fastest(func):
    """The shortest time in seconds of REPEATS calls of func()."""
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return min(times)


def evaluate(load_audio, arg, out, prefix):
    """Score and time the trackers on the audio that load_audio(arg) puts in `audio`."""
    load_audio(arg)
    talkers = list(audio)
    seconds = sum(len(x)/fs for s in talkers for x, fs, *_ in audio[s])
    joined = {s: (np.concatenate([x for x, *_ in audio[s]]), audio[s][0][1]) for s in talkers}
    with warnings.catch_warnings():      # stop if a talker has too little speech for a range to be fitted
        warnings.filterwarnings('error', message='get_f0_range')
        auto = {s: tuple(b.phon.get_f0_range(*joined[s])) for s in talkers}
    print('automatic ranges:', auto, flush=True)
    jobs = []
    for s in talkers:
        low, high = auto[s]
        grid = {(int(round(a*low)), int(round(c*high))) for a in LOW_FACTORS for c in HIGH_FACTORS}
        grid = sorted({r for r in grid if r[1] > 1.5*r[0]} | {tuple(DEFAULT)} )
        jobs += [(s, t, r) for t in TRACKERS for r in grid]
    with ProcessPoolExecutor(initializer=load_audio, initargs=(arg,)) as pool:
        results = dict(zip(jobs, pool.map(run, jobs)))

    stats = {j: b.f0_stats(*v) for j, v in results.items()}
    for t in TRACKERS:                        # warm up
        run((talkers[0], t, tuple(DEFAULT)))
    rows, chosen = [], []
    for t in TRACKERS:
        keys = {'default': [], 'auto': [], 'grid': []}
        for s in talkers:
            start = (s, t, auto[s])
            # don't win by giving no value in the hard frames (get_f0_acd returns NaN)
            allowed = [j for j in jobs if j[:2] == (s, t) and stats[j]['coverage_%'] >= stats[start]['coverage_%'] - 1]
            best = min(allowed, key=lambda j: stats[j]['rmse_Hz'])
            default = (s, t, tuple(DEFAULT))
            keys['default'].append(default), keys['auto'].append(start), keys['grid'].append(best)
            chosen.append({'talker': s, 'tracker': t, 'auto': '%d-%d' % auto[s], 'best': '%d-%d' % best[2],
                           'rmse_default': stats[default]['rmse_Hz'], 'rmse_auto': stats[start]['rmse_Hz'],
                           'rmse_best': stats[best]['rmse_Hz']})
        for setting, group in keys.items():
            ms = 1000*sum(fastest(lambda: run(j)) for j in group)/seconds
            for who in ('all', 'f', 'm'):
                part = [j for j in group if who == 'all' or j[0].startswith(who) or j[0] == {'f': 'sb', 'm': 'rl'}[who]]
                if part:
                    ref, est = (np.concatenate([results[j][k] for j in part]) for k in (0, 1))
                    rows.append({'talkers': who, 'tracker': t, 'setting': setting, **b.f0_stats(ref, est),
                                 'ms_per_s': ms if who == 'all' else np.nan})

    df, chosen = pd.DataFrame(rows), pd.DataFrame(chosen)
    df.to_csv(out/f'{prefix}_pooled.csv', index=False)
    chosen.to_csv(out/f'{prefix}_ranges.csv', index=False)
    range_ms = 1000*sum(fastest(lambda: b.phon.get_f0_range(*joined[s])) for s in talkers)/seconds
    print(f'seconds of audio: {seconds:.0f}; voiced reference frames:',
          sum(len(t) for s in talkers for _, _, t, _ in audio[s]))
    print(f'get_f0_range(): {range_ms:.1f} ms per s of audio')
    print(df[['talkers', 'tracker', 'setting', 'rmse_Hz', 'corr', 'gross_%', 'ms_per_s', 'coverage_%']]
          .to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(chosen.to_string(index=False, float_format=lambda v: f'{v:.1f}'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('corpus', type=Path, help='the fda_eval directory (containing rl/ and sb/)')
    parser.add_argument('--out', type=Path, default=Path('fda_eval_results'), help='where to write the CSV files')
    parser.add_argument('--noise', choices=['babble', 'party', 'restaurant'], help='mix this noise into the audio')
    parser.add_argument('--snr', type=float, default=5, help='signal-to-noise ratio in dB for --noise (default 5)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.noise:
        evaluate(load, (args.corpus, args.noise, args.snr), args.out, f'grid_{args.noise}{args.snr:g}')
    else:
        evaluate(load, args.corpus, args.out, 'grid')
