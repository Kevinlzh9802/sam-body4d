#!/usr/bin/env python3
"""
Overlay video of Stage 1 masks for a frame range, gap-filled masks marked apart (for the user to look at).

Forward masks: filled in the person's colour, labelled with the real ID. Gap-filled masks (id_mapping.json `backfill`
entries): hatched in the person's colour with an outline, labelled "+ID". Caption: camera, batch frame, world time.

python scripts/render_backfill.py --seq-dir <camXX_batchBB> --video-root <root> [--video-layout cam|seq]
    --frames 6000-9599 --out <file.mp4> [--world-csv <camXX_world_time.csv> --world-shift-ticks 654]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from utils.cosilab_camera import ffmpeg_exe  # noqa: E402
from utils.backfill import MaskArchive, seg_c2a  # noqa: E402


def colour(pid: int):
    rng = np.random.RandomState((pid * 7919 + 13) % (2 ** 32))
    h = rng.randint(0, 180)
    hsv = np.uint8([[[h, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def world_times(path, shift_ticks, batch):
    if not path:
        return {}
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            h, m, s = r['world_timestamp'].split(':')
            t = int(h) * 3600 + int(m) * 60 + float(s) + shift_ticks / 60.0
            out[int(r['session_frame']) - (batch - 1) * 18000] = t
    return out


def fmt(t):
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    return f'{h:02d}:{m:02d}:{t % 60:06.3f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq-dir', required=True)
    ap.add_argument('--video-root', required=True)
    ap.add_argument('--video-layout', choices=['cam', 'seq'], default='cam')
    ap.add_argument('--frames', required=True, help='batch frames first-last (inclusive)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--world-csv', default=None)
    ap.add_argument('--world-shift-ticks', type=int, default=0)
    ap.add_argument('--label', default=None)
    ap.add_argument('--alpha', type=float, default=0.45)
    args = ap.parse_args()

    seq = os.path.basename(os.path.normpath(args.seq_dir))
    cam, batch = seq.split('_batch')[0], int(seq.split('_batch')[1])
    lo, hi = map(int, args.frames.split('-'))
    arc = MaskArchive(args.seq_dir)
    segs = [s for s in arc.segments if int(s['frame_end']) >= lo and int(s['frame_start']) <= hi]
    wt = world_times(args.world_csv, args.world_shift_ticks, batch)
    label = args.label or cam

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + '.part.mp4'
    W, H = 960, 540
    p = subprocess.Popen([ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                          '-r', '60000/1001', '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', tmp],
                         stdin=subprocess.PIPE)
    stats = {'frames': 0, 'forward_masks': 0, 'backfill_masks': 0, 'backfill_pixels': 0, 'per_segment': []}
    yy, xx = np.mgrid[0:H, 0:W]
    hatch = ((xx + yy) // 6) % 2 == 0
    for s in segs:
        key = s['segment_key']
        f0, f1 = int(s['frame_start']), int(s['frame_end'])
        a, b = max(lo, f0), min(hi, f1)
        c2a = seg_c2a(s)
        bf_ids = {int(x['consecutive_id']) for x in s.get('backfill', [])}
        sub = cam if args.video_layout == 'cam' else seq
        cap = cv2.VideoCapture(os.path.join(args.video_root, sub, f'{key}.mp4'))
        i = 0
        nb = 0
        while i <= b - f0:
            ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f'{key}: video ended at {i}, need {b - f0 + 1} frames')
            if i < a - f0:
                i += 1
                continue
            g = f0 + i
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA) if fr.shape[:2] != (H, W) else fr
            m = arc.read(g) if arc.has(g) else np.zeros((H, W), np.uint8)
            over = fr.copy()
            labels = []
            for c in np.unique(m):
                if c == 0:
                    continue
                pid = c2a.get(int(c), int(c))
                pm = m == c
                col = colour(pid)
                if int(c) in bf_ids:
                    over[pm & hatch] = col
                    cnts, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(fr, cnts, -1, col, 2)
                    labels.append((pm, f'+{pid}', col))
                    stats['backfill_masks'] += 1
                    stats['backfill_pixels'] += int(pm.sum())
                    nb += 1
                else:
                    over[pm] = col
                    labels.append((pm, str(pid), col))
                    stats['forward_masks'] += 1
            fr = cv2.addWeighted(over, args.alpha, fr, 1 - args.alpha, 0)
            for pm, txt, col in labels:
                ys, xs = np.nonzero(pm)
                org = (int(xs.mean()) - 8, int(ys.mean()) + 5)
                cv2.putText(fr, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(fr, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cap_txt = f'{label} batch{batch:02d} frame {g}' + (f'  world {fmt(wt[g])}' if g in wt else '')
            cv2.rectangle(fr, (0, 0), (W, 20), (0, 0, 0), -1)
            cv2.putText(fr, cap_txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            p.stdin.write(fr.tobytes())
            stats['frames'] += 1
            i += 1
        cap.release()
        stats['per_segment'].append({'segment_key': key, 'frames': [a, b], 'backfill_mask_frames': nb,
                                     'backfill_people': sorted(x['actual_id'] for x in s.get('backfill', []))})
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError('ffmpeg failed')
    os.replace(tmp, args.out)
    if args.world_csv:
        ts = [wt[g] for g in (lo, hi) if g in wt]
        stats['world_span_s'] = round(ts[1] - ts[0], 4) if len(ts) == 2 else None
        stats['world_start'] = fmt(ts[0]) if ts else None
    with open(os.path.splitext(args.out)[0] + '.json', 'w') as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != 'per_segment'}))


if __name__ == '__main__':
    main()
