#!/usr/bin/env python3
"""Compare the smoothing of multi-view fits of the same frames, per body part (numbers only).

Per fit and body-part group:
  jitter_slow  median 3D acceleration (mm/frame^2) of the group's keypoints on frames where they move slowly
               (speed below --slow cm/frame): shaking that should not be there
  reproj       median distance (px) between the projected keypoints and the Stage 2 2D keypoints (confidence >= 0.5)
               over every camera of the fit; reproj_fast the same on the group's fastest 10% of frames: motion
               flattened by the smoothing shows up there
Plus the fits' own per-camera keypoint error and IoU medians (summary.json).

python scripts/smoothing_compare.py <fit A> <fit B> [...]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_DIR, os.path.join(REPO_DIR, 'models', 'sam_3d_body')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from models.sam_3d_body.sam_3d_body.models.meta_arch.mhr_io import load_raw_mhr  # noqa: E402
from utils import cosilab_camera as cc  # noqa: E402
from utils.world_bodies import camera_from_floor, project  # noqa: E402

GROUPS = {'pelvis (hips)': [9, 10], 'spine (shoulders)': [5, 6], 'head': [0, 1, 2, 3, 4], 'legs': list(range(11, 21)),
          'elbows': [7, 8], 'hands': list(range(21, 63))}


def load_fit(fit):
    with open(os.path.join(fit, 'summary.json')) as fh:
        s = json.load(fh)
    bodies = {}
    for n in sorted(os.listdir(os.path.join(fit, 'world'))):
        if n.endswith('.npz'):
            with np.load(os.path.join(fit, 'world', n)) as z:
                bodies[int(n[:-4])] = (z['frame_names'].astype(np.int64), z['keypoints'].astype(np.float64))
    return s, bodies


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('fits', nargs='+')
    ap.add_argument('--slow', type=float, default=0.3, help='cm/frame (18 cm/s)')
    args = ap.parse_args()
    fits = {f: load_fit(f) for f in args.fits}
    s0 = fits[args.fits[0]][0]
    # 2D keypoints: Stage 2 of every camera of the first fit (the same for all fits compared)
    obs = {}
    for inp in s0['inputs']:
        pay = load_raw_mhr(inp)
        meta = pay.get('meta', {})
        seq = os.path.basename(os.path.dirname(inp))
        cam = cc.load_camera(cc.parse_seq(seq)[0]).scaled(meta['image_size'][0] / cc.FULL_SIZE[0])
        d = {}
        for fr in pay['frames']:
            for p in fr['people']:
                if p.get('kp2d') is not None and int(p['obj_id']) >= 0:
                    d[(int(fr['frame']), int(p['obj_id']))] = (np.asarray(p['kp2d']), np.asarray(p['kp_conf']))
        obs[seq] = (cam, d)
    out = {}
    for f, (s, bodies) in fits.items():
        res = {g: {'acc': [], 'err': [], 'err_fast': []} for g in GROUPS}
        Rts = {seq: camera_from_floor(cam, s) for seq, (cam, _) in obs.items()}
        for pid, (frames, kp) in bodies.items():
            ok = np.diff(frames) == 1
            vel = np.linalg.norm(np.diff(kp, axis=0), axis=-1)            # (T-1, 70) cm/frame
            acc = np.linalg.norm(kp[2:] - 2 * kp[1:-1] + kp[:-2], axis=-1) * 10   # (T-2, 70) mm/frame^2
            okacc = ok[1:] & ok[:-1]
            speed = np.zeros_like(kp[..., 0])
            speed[1:-1] = (vel[1:] + vel[:-1]) / 2
            for g, idx in GROUPS.items():
                sp = speed[1:-1, idx].mean(1)
                slow = okacc & (sp < args.slow)
                res[g]['acc'].extend(acc[slow][:, idx].mean(1).tolist())
                gsp = speed[:, idx].mean(1)
                fast_thr = np.quantile(gsp, 0.9) if len(gsp) else np.inf
                for seq, (cam, d) in obs.items():
                    px, _ = project(cam, Rts[seq], kp[:, idx])
                    for i, fr in enumerate(frames):
                        o = d.get((int(fr), pid))
                        if o is None:
                            continue
                        c = o[1][idx] >= 0.5
                        if not c.any():
                            continue
                        e = np.linalg.norm(px[i][c] - o[0][idx][c], axis=-1).mean()
                        res[g]['err'].append(e)
                        if gsp[i] >= fast_thr:
                            res[g]['err_fast'].append(e)
        out[f] = {g: {'jitter_slow_mm_f2': round(float(np.median(v['acc'])), 3) if v['acc'] else None,
                      'reproj_px': round(float(np.median(v['err'])), 2) if v['err'] else None,
                      'reproj_fast_px': round(float(np.median(v['err_fast'])), 2) if v['err_fast'] else None}
                  for g, v in res.items()}
        kpm = [c['kp_px_median'] for p in s['people'].values() if isinstance(p, dict)
               for k, c in p.get('final', {}).items() if k != '_body' and 'kp_px_median' in c]
        iou = [c['iou'] for p in s['people'].values() if isinstance(p, dict)
               for k, c in p.get('final', {}).items() if k != '_body' and c.get('iou') is not None]
        out[f]['_fit'] = {'kp_px_median': round(float(np.median(kpm)), 2), 'iou_median': round(float(np.median(iou)), 3)}
    names = [os.path.basename(f.rstrip('/')) for f in args.fits]
    print(f'{"group":20s}' + ''.join(f'{n:>34s}' for n in names))
    for g in list(GROUPS) + ['_fit']:
        keys = out[args.fits[0]][g].keys()
        for k in keys:
            print(f'{g[:20]:20s}' + ''.join(f'{k + " " + str(out[f][g][k]):>34s}' for f in args.fits))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
