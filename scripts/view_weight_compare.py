#!/usr/bin/env python3
"""Compare multi-view fits of the same frames on their held-out camera (numbers only).

Per fit (summary.json of stage3_mvfit with --holdout): the held-out camera's keypoint reprojection error (px, median
and p90 of the per-person values, weighted by samples) and silhouette IoU, plus the same for the fitted cameras, and
the frames dropped by the outlier test.

python scripts/view_weight_compare.py <fit dir> [...]
"""
import json
import os
import sys

import numpy as np


def wmed(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    if len(v) == 0 or w.sum() == 0:
        return float('nan')
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def main(dirs):
    print(f"{'fit':28s} {'held-out':9s} {'kp med':>7s} {'kp p90':>7s} {'IoU':>6s} {'people':>6s} | "
          f"{'fitted kp med':>13s} {'IoU':>6s} | outlier frames")
    for d in dirs:
        p = os.path.join(d, 'summary.json')
        if not os.path.exists(p):
            print(f'{os.path.basename(d):28s} (no summary.json)')
            continue
        s = json.load(open(p))
        held = {'kp': [], 'p90': [], 'iou': [], 'w': []}
        fit = {'kp': [], 'iou': [], 'w': []}
        hname = '-'
        drops = {}
        for pid, per in s['people'].items():
            for cam, m in per.get('final', {}).items():
                if not cam.startswith('cam') or not m.get('samples'):
                    continue
                if 'held out' in cam:
                    hname = cam.split()[0]
                    held['kp'].append(m['kp_px_median']); held['p90'].append(m['kp_px_p90'])
                    held['iou'].append(m.get('iou', np.nan)); held['w'].append(m['samples'])
                else:
                    fit['kp'].append(m['kp_px_median']); fit['iou'].append(m.get('iou', np.nan))
                    fit['w'].append(m['samples'])
            for cam, n in (per.get('stats', {}).get('outlier_frames') or {}).items():
                drops[cam] = drops.get(cam, 0) + n
        print(f"{os.path.basename(d.rstrip('/')):28s} {hname:9s} {wmed(held['kp'], held['w']):7.2f} "
              f"{wmed(held['p90'], held['w']):7.2f} {wmed(held['iou'], held['w']):6.3f} {len(held['w']):6d} | "
              f"{wmed(fit['kp'], fit['w']):13.2f} {wmed(fit['iou'], fit['w']):6.3f} | "
              + (', '.join(f'{c} {n}' for c, n in sorted(drops.items())) or '-'))


if __name__ == '__main__':
    main(sys.argv[1:])
