"""f0 trackers on the ASC corpus against EGG: default, automatic and grid-searched `f0_range`.

    python test/bench_asc_grid.py /path/to/asc/corpus [--files 4] [--seed 1] [--out DIR]

The corpus has a directory for each talker, with stereo files (audio in channel 0, EGG in channel 1).
The settings and timing are those of `bench_fda_grid.py`.  The reference is the `f0` column of `egg_to_oq()` (defaults) in the frames that it marks as voiced.  The
same random files of each talker are used for every setting.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import bench_fda_grid as g

EDGE = 0.05                     # seconds left out at each end of a file


def choose_files(corpus, n, seed):
    rng = np.random.default_rng(seed)
    chosen = {}
    for talker in sorted(p for p in corpus.iterdir() if p.is_dir()):
        files = sorted(talker.glob('*.wav'))
        chosen[talker.name] = [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)), replace=False))]
    return chosen


def load(files):
    warnings.filterwarnings('ignore')
    for talker, paths in files.items():
        g.audio[talker] = []
        for path in paths:
            x, egg, fs = g.b.phon.loadsig(str(path), chansel=[0, 1])
            ref = g.b.phon.egg_to_oq(egg, fs)
            t, f0 = ref.sec.to_numpy(), ref.f0.to_numpy()
            k = ref.voiced.to_numpy() & np.isfinite(f0) & (t > EDGE) & (t < len(x)/fs - EDGE)
            g.audio[talker].append((x, fs, t[k], f0[k]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('corpus', type=Path, help='directory with a directory of stereo wav files per talker')
    parser.add_argument('--files', type=int, default=4, help='files per talker')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', type=Path, default=Path('fda_eval_results'), help='where to write the CSV files')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = choose_files(args.corpus, args.files, args.seed)
    pd.DataFrame([(s, p.name) for s in files for p in files[s]], columns=['talker', 'file']).to_csv(
        args.out/'asc_files.csv', index=False)
    g.evaluate(load, files, args.out, 'asc')
