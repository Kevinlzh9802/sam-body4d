"""Identity consistency repair of one Stage 1 folder (camXX_batchBB), before the gap-fill. CPU only.

  python scripts/consistency_repair.py --seq-in <stage1>/cam05_batch01 --seq-out <out>/cam05_batch01 \
      [--next-seq-in <stage1>/cam05_batch02] [--segments 11-17] [--dry-run]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.backfill import MaskArchive
from utils.consistency import ConsistencyConfig, apply_repairs, find_repairs

ap = argparse.ArgumentParser()
ap.add_argument('--seq-in', required=True)
ap.add_argument('--seq-out')
ap.add_argument('--next-seq-in')
ap.add_argument('--segments', help='1-based a-b range to judge (default all)')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()
arc = MaskArchive(a.seq_in)
nxt = MaskArchive(a.next_seq_in) if a.next_seq_in and os.path.exists(a.next_seq_in) else None
only = None
if a.segments:
    lo, hi = map(int, a.segments.split('-'))
    only = set(range(lo - 1, hi))
rep = find_repairs(arc, ConsistencyConfig(), nxt, only)
for k in ('wrong_prompt', 'takeover', 'cut_track'):
    for x in rep[k]:
        print(k, json.dumps(x))
if not a.dry_run:
    apply_repairs(arc, rep, a.seq_out)
    print(f'[INFO] wrote {a.seq_out}')
