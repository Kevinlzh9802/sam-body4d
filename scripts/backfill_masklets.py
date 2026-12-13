#!/usr/bin/env python3
"""
Backward gap-fill of Stage 1 masklets (utils/backfill.py) for one or more camXX_batchBB folders.

People prompted at the first frame of segment k+1 but not at segment k are tracked backward through segment k with
SAM-3 (their own mask as prompt) and written where the forward masks leave background. The input folders are only
read; the result goes to <out-root>/<seq>/ in the Stage 1 layout plus backfill_report.json.

Segment videos: <video-root>/<seq-or-cam>/<segment_key>.mp4, scaled to the masks' size on the fly. --video-layout
cam (default; the 4TU keypoints/video_segs_raw/camXX/camXX_segNNN.mp4) or seq (Stage 1's video_segs_10s/<seq>/).

python scripts/backfill_masklets.py --in-root <sam3_output> --video-root <video_segs_raw> --out-root <out> \
    --cam 1 --batch 2 [--segments 0-4] [--agree-sample 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from utils.backfill import BackfillConfig, SegmentSource, backfill_sequence  # noqa: E402


def parse_spec(spec: str):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in-root', required=True, help='folder with camXX_batchBB Stage 1 outputs (read only)')
    ap.add_argument('--video-root', required=True)
    ap.add_argument('--video-layout', choices=['cam', 'seq'], default='cam')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--cam', type=int, required=True)
    ap.add_argument('--batch', required=True, help='batch spec, e.g. 2 or 1-7')
    ap.add_argument('--segments', default=None, help='0-based segment indices within the batch (default all)')
    ap.add_argument('--agree-sample', type=int, default=3,
                    help='filled segments per batch with the agreement check (people in both k and k+1)')
    ap.add_argument('--empty-run', type=int, default=15)
    ap.add_argument('--max-covered', type=float, default=0.5)
    ap.add_argument('--config', default=os.path.join(REPO_DIR, 'configs', 'body4d.yaml'))
    ap.add_argument('--work-dir', default=os.environ.get('TMPDIR'))
    ap.add_argument('--offload-to-cpu', action='store_true')
    ap.add_argument('--consistency', action='store_true',
                    help='identity consistency repair first (utils/consistency.py), into the work dir; its report is '
                         'copied next to the output')
    ap.add_argument('--dry-run', action='store_true', help='no SAM-3: list the people to fill per segment')
    args = ap.parse_args()

    cam = f'cam{args.cam:02d}'
    cfg = BackfillConfig(empty_run=args.empty_run, max_covered=args.max_covered, offload_to_cpu=args.offload_to_cpu)

    def segment_video_for(seq):
        def f(key: str) -> SegmentSource:
            sub = cam if args.video_layout == 'cam' else seq
            p = os.path.join(args.video_root, sub, f'{key}.mp4')
            if not os.path.exists(p) and args.video_layout == 'seq':
                # the next batch's first segment lives in the next batch's folder
                b = int(seq[-2:]) + 1
                p = os.path.join(args.video_root, f'{cam}_batch{b:02d}', f'{key}.mp4')
            return SegmentSource(p)
        return f

    predictor = None
    if not args.dry_run:
        import torch
        from omegaconf import OmegaConf
        from utils.model_factory import build_sam3_from_config
        print(f'[INFO] device: {"cuda" if torch.cuda.is_available() else "cpu"}')
        _, predictor = build_sam3_from_config(OmegaConf.load(args.config))

    for b in parse_spec(args.batch):
        seq = f'{cam}_batch{b:02d}'
        seq_in = os.path.join(args.in_root, seq)
        nxt = os.path.join(args.in_root, f'{cam}_batch{b + 1:02d}')
        nxt = nxt if os.path.exists(os.path.join(nxt, 'id_mapping.json')) else None
        if args.dry_run:
            with open(os.path.join(seq_in, 'id_mapping.json')) as fh:
                segs = json.load(fh)['segments']
            nsegs = segs[1:]
            if nxt:
                with open(os.path.join(nxt, 'id_mapping.json')) as fh:
                    nsegs = nsegs + json.load(fh)['segments'][:1]
            for s, n in zip(segs, nsegs):
                new = set(n['consecutive_to_actual'].values()) - set(s['consecutive_to_actual'].values())
                if new:
                    print(f'{s["segment_key"]}: {sorted(new)}')
            continue
        t0 = time.time()
        if args.consistency:
            from utils.backfill import MaskArchive
            from utils.consistency import ConsistencyConfig, apply_repairs, find_repairs
            arc = MaskArchive(seq_in)
            nxt_arc = MaskArchive(nxt) if nxt else None
            seq_in = os.path.join(args.work_dir or os.path.join(args.out_root, '_work'), f'{seq}_consistency')
            apply_repairs(arc, find_repairs(arc, ConsistencyConfig(), nxt_arc), seq_in)
        rep = backfill_sequence(
            predictor, seq_in, os.path.join(args.out_root, seq), segment_video_for(seq), next_seq_in=nxt, cfg=cfg,
            segments=parse_spec(args.segments) if args.segments else None, agree_sample=args.agree_sample,
            work_dir=args.work_dir)
        if args.consistency:
            import shutil
            shutil.copyfile(os.path.join(seq_in, 'consistency_report.json'),
                            os.path.join(args.out_root, seq, 'consistency_report.json'))
        print(f'[INFO] {seq}: {rep["people_filled"]} people filled, {rep["frames_changed"]} frames changed, '
              f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
