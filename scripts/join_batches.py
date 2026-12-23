#!/usr/bin/env python3
"""Join the per-batch multi-view fits of a session into continuous 3D keypoints.

Each batch fit made with stage3_mvfit.py --context-before/--context-after (job_scripts/stage3_mvfit.sh -context N)
also covers N frames of the neighbouring batches. Over the 2N frames around a boundary both fits exist; there the
keypoints (and body positions) are blended linearly from the earlier batch's fit to the later one's, so nothing jumps
at a batch boundary. Every batch is also expressed in one floor frame, the first listed batch's (the fits each fit their
own floor, a few mm apart), so the floor does not jump either.

Output per batch fit: <fit>/world_joined/<pid>.npz with keypoints (T, 70, 3) cm, trans_cm (T, 3), frame_names (the
batch's own frames only, '%08d'), floor_frame_from (the fit whose floor frame is used); the other parameters stay in
world/ (not blended).

python scripts/join_batches.py --fit-pattern <mvfit>/s2b{b:02d}_full --batches 1-7 [--context 120]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from utils import cosilab_camera as cc  # noqa: E402

KEYS = ('keypoints', 'trans_cm')


def parse_spec(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out.extend(range(int(a), int(b or a) + 1))
    return out


def floor_of(fit):
    with open(os.path.join(fit, 'summary.json')) as fh:
        s = json.load(fh)
    ws = float(s.get('args', {}).get('world_scale', 100.0))
    return np.asarray(s['floor_frame']['R'], np.float64), np.asarray(s['floor_frame']['origin_m'], np.float64), ws


def load_people(fit, to_ref):
    """pid -> {frame: index} and the keypoints / trans_cm in the reference floor frame."""
    R, o, ws = floor_of(fit)
    Rr, orr, wr = to_ref

    def conv(X):   # floor frame of this fit (ws units) -> world (m) -> reference floor frame (wr units)
        Xw = (X.astype(np.float64) / ws) @ R + o
        return (((Xw - orr) @ Rr.T) * wr).astype(np.float32)

    out = {}
    wdir = os.path.join(fit, 'world')
    for name in sorted(os.listdir(wdir)):
        if not name.endswith('.npz'):
            continue
        with np.load(os.path.join(wdir, name)) as z:
            frames = z['frame_names'].astype(np.int64)
            out[int(name[:-4])] = {'frames': frames, 'keypoints': conv(z['keypoints']), 'trans_cm': conv(z['trans_cm'])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fit-pattern', required=True, help='fit folder per batch, e.g. <mvfit>/s2b{b:02d}_full')
    ap.add_argument('--batches', required=True, help='e.g. 1-7 (consecutive batches are joined)')
    ap.add_argument('--context', type=int, default=120, help='the fits\' -context N')
    ap.add_argument('--out-name', default='world_joined')
    args = ap.parse_args()

    B = cc.BATCH_FRAMES
    N = args.context
    batches = parse_spec(args.batches)
    fits = {b: args.fit_pattern.format(b=b) for b in batches}
    missing = [f for f in fits.values() if not os.path.exists(os.path.join(f, 'summary.json'))]
    if missing:
        sys.exit(f'[ERROR] no fit in {missing}')
    ref = floor_of(fits[batches[0]])
    people = {b: load_people(fits[b], ref) for b in batches}
    report = {'reference_floor': fits[batches[0]], 'context': N, 'batches': {}}

    for b in batches:
        prev, nxt = people.get(b - 1), people.get(b + 1)
        odir = os.path.join(fits[b], args.out_name)
        os.makedirs(odir, exist_ok=True)
        rep = {'people': 0, 'blended_before': 0, 'blended_after': 0}
        for pid, d in people[b].items():
            own = (d['frames'] >= 0) & (d['frames'] < B)
            frames = d['frames'][own]
            vals = {k: d[k][own].copy() for k in KEYS}
            row = {int(f): i for i, f in enumerate(frames)}
            # boundary with the next batch: frames B-N..B+N-1 of this batch's numbering, weight 0 -> 1 towards next
            # boundary with the previous batch: frames -N..N-1, weight 1 -> 0 away from the previous one
            for other, shift, lo, side in ((nxt, B, B - N, 'blended_after'), (prev, -B, -N, 'blended_before')):
                if other is None or pid not in other:
                    continue
                o = other[pid]
                oidx = {int(f) + shift: i for i, f in enumerate(o['frames'])}   # other fit's frames in ours
                sidx = {int(f): i for i, f in enumerate(d['frames'])}           # ours, context included
                n = 0
                avail = [f for f in range(lo, lo + 2 * N) if f in row and f in oidx and f in sidx]
                # Only one fit covers the overlap (e.g. the earlier batch was fitted before the later one's Stage 2
                # existed, so it has no context after its end): the blend then runs over the N frames on our side,
                # fully from one fit to the other, and the other batch keeps its own values: no step at the boundary
                half = 0 if avail and max(avail) < lo + N else (1 if avail and min(avail) >= lo + N else None)
                one_sided = half is not None and not any(            # our fit has no context on the far side
                    lo + (1 - half) * N <= int(f) < lo + (2 - half) * N for f in d['frames'])
                for f in avail:
                    w = (f - lo + 0.5) / (2 * N)       # share of the later batch's fit
                    if one_sided:
                        w = (f - lo - half * N + 0.5) / N
                    w_other = w if side == 'blended_after' else 1 - w
                    for k in KEYS:
                        vals[k][row[f]] = (1 - w_other) * d[k][sidx[f]] + w_other * o[k][oidx[f]]
                    n += 1
                rep[side] += n
            np.savez_compressed(os.path.join(odir, f'{pid}.npz'), keypoints=vals['keypoints'],
                                trans_cm=vals['trans_cm'], frame_names=np.array([f'{f:08d}' for f in frames]),
                                floor_frame_from=fits[batches[0]])
            rep['people'] += 1
        report['batches'][b] = rep
        print(f'[INFO] batch {b}: {rep["people"]} people -> {odir}; blended frames: {rep["blended_before"]} before, '
              f'{rep["blended_after"]} after', flush=True)
    with open(args.fit_pattern.format(b=batches[0]) + '_join_report.json', 'w') as fh:
        json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
